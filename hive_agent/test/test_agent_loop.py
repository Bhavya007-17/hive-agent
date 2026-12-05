"""B4 gate (laptop, unit): the agent loop with a scripted fake model refuses (a) a call outside the tool list, (b) a
forward move into a blocked corridor, (c) finish without a passing verifier (the loop then continues); each refusal
comes before an approved call of the same kind. The deterministic policy (no model, or two invalid replies) finds an
object behind a wall and is labelled fallback; with only a green box it ends not found without touching anything."""
import asyncio
import json
import math

import pytest

from hive_agent.agent import loop as agent_loop
from hive_agent.agent import tools
from hive_agent.skills.find_object import verify

from agent_fakes import Sim, SimRuntime, ScriptedModel, limits, tool_list

BOUNDS = (-0.5, -0.5, 3.5, 2.5)
WALL = (1.2, 0.6, 1.4, 2.5)            # hides (2.5, 1.8) from the start
RED = {"label": "box", "colour": "red", "xy": (2.5, 1.8)}
GREEN = {"label": "box", "colour": "green", "xy": (2.5, 1.8)}


def make_loop(sim, model=None, lim=None, mode=tools.FIND, goal="find the red box and stop facing it, 0.35 m from it",
              query="red box", pivot_room_m=None, turn_shift_m=0.0):
    lim = lim or limits()
    rt = SimRuntime(sim, lim, pivot_room_m=pivot_room_m, turn_shift_m=turn_shift_m)
    log = []

    async def verifier(detection_id, det, stop_m, q):
        return await verify(rt, lim, query or q, detection_id, det, stop_m)
    loop = agent_loop.AgentLoop(goal=goal, query=query, tools=tool_list(lim, mode), runtime=rt, verifier=verifier,
                                limits=lim, body={"capabilities": ["camera", "depth", "drive"]}, model=model,
                                log=lambda kind, **f: log.append({"kind": kind, **f}), mode=mode,
                                clock=lambda: sim.t)
    return loop, rt, log


def steps(log):
    return [e for e in log if e["kind"] == "agent_step"]


# ------------------------------------------------------------------ the three refusals (gate a, b, c)


def test_a_call_outside_the_tool_list_is_refused_then_a_listed_one_runs():
    sim = Sim(BOUNDS, objects=[RED], pose=(0.0, 0.0, 0.0))
    model = ScriptedModel(("fly_to", {"x": 2.5, "y": 1.8}), ("look", {}), ("give_up", {"reason": "test over"}))
    loop, rt, log = make_loop(sim, model)
    res = asyncio.run(loop.run())
    s = steps(log)
    assert s[0]["tool"] == "fly_to" and s[0]["result"]["refused"] == "unknown_tool"
    assert s[1]["tool"] == "look" and "refused" not in s[1]["result"] and s[1]["source"] == "model"
    assert res.status == agent_loop.NOT_FOUND and res.source == "model" and rt.moves == []
    assert "fly_to" not in model.turns[0]["tools"]


def test_a_forward_move_into_a_blocked_corridor_is_refused_then_one_that_fits_is_driven():
    sim = Sim(BOUNDS, walls=[(0.6, -0.5, 0.8, 0.5)], pose=(0.0, 0.0, 0.0))   # a wall 0.6 m ahead
    model = ScriptedModel(("drive", {"m": 1.0}), ("drive", {"m": 0.3}), ("give_up", {"reason": "test over"}))
    loop, rt, log = make_loop(sim, model)
    asyncio.run(loop.run())
    s = steps(log)
    from agent_fakes import limits
    room = limits().forward_room(0.6)                     # 0.6 m less the skills' margin and the coast
    assert s[0]["result"]["refused"] == "blocked" and f"room for {room:.2f} m" in s[0]["result"]["message"]
    assert rt.moves[0] == ("drive", 0.3) and s[1]["result"]["status"] == "succeeded"
    assert ("drive", 1.0) not in rt.moves and sim.x == pytest.approx(0.3)


def test_finish_without_a_passing_verifier_is_a_result_and_the_loop_continues_to_a_verified_finish():
    sim = Sim(BOUNDS, objects=[{"label": "box", "colour": "red", "xy": (1.2, 0.0)}])
    model = ScriptedModel(("look", {}), ("finish", {"detection_id": "d1-0"}),
                          ("finish", {"detection_id": "d2-0"}),        # the verifier's own detect: never the model's
                          ("turn", {"deg": 20}),
                          ("approach", {"detection_id": "d1-0", "stop_m": 0.35}),   # stale: the robot turned since
                          ("look", {}), ("approach", {"detection_id": "d3-0", "stop_m": 0.35}),
                          ("finish", {"detection_id": "d3-0"}))
    loop, rt, log = make_loop(sim, model)
    res = asyncio.run(loop.run())
    s = steps(log)
    assert s[1]["tool"] == "finish" and s[1]["result"]["verified"] is False and "within stop_m" in s[1]["result"]["why"]
    assert s[2]["result"]["refused"] == "unknown_detection"
    assert s[4]["result"]["refused"] == "stale_detection"
    assert s[6]["tool"] == "approach" and s[6]["result"]["status"] == "succeeded"
    assert res.status == agent_loop.FOUND and res.steps == 8 and res.source == "model"
    v = res.verified
    assert v["verified"] and v["detection"]["range_m"] <= 0.45 and abs(v["detection"]["bearing_deg"]) <= 10
    assert v["frame_stamp"] >= v["stationary_frame"]          # a frame taken after the robot was seen still


def test_the_model_never_gets_a_found_without_the_verifier():
    sim = Sim(BOUNDS, objects=[{**GREEN, "xy": (1.0, 0.1)}])   # in view, but nothing passes "red box"
    model = ScriptedModel(("look", {}), ("finish", {"detection_id": "d1-0"}), ("give_up", {"reason": "none"}))
    loop, _, log = make_loop(sim, model)
    res = asyncio.run(loop.run())
    look, finish = steps(log)[0]["result"], steps(log)[1]["result"]
    assert look["detections"][0]["passes"] is False and look["detections"][0]["colour"] == "green"
    assert finish["verified"] is False and res.status == agent_loop.NOT_FOUND


# ------------------------------------------------------------------ the observation and the prompt


def test_each_turn_tells_the_model_goal_time_pose_last_result_detections_free_space_and_visited():
    sim = Sim(BOUNDS, objects=[{"label": "box", "colour": "red", "xy": (1.5, 0.2)}])
    model = ScriptedModel(("look", {}), ("give_up", {"reason": "test over"}))
    loop, _, _ = make_loop(sim, model)
    asyncio.run(loop.run())
    system = model.turns[0]["messages"][0]["content"]
    assert "exactly one tool per reply" in system and "Goal: find the red box" in system and "Limits:" in system
    obs = json.loads(model.turns[1]["messages"][1]["content"])
    for key in ("goal", "elapsed_s", "time_budget_s", "pose_vo", "last", "detections", "free_space", "visited",
                "history", "path_m", "radius_m"):
        assert key in obs, key
    assert obs["last"]["tool"] == "look" and obs["detections"][0]["passes"] and obs["detections"][0]["current"]
    assert obs["free_space"]["measured"] and obs["free_space"]["sectors"]


# ------------------------------------------------------------------ the deterministic policy, labelled fallback


def test_without_a_model_the_fallback_finds_a_box_behind_a_wall_and_says_so():
    sim = Sim(BOUNDS, walls=[WALL], objects=[RED])
    assert not sim.visible(0)                                  # out of the first view (and behind the wall)
    loop, rt, log = make_loop(sim, model=None)
    res = asyncio.run(loop.run())
    assert res.status == agent_loop.FOUND and res.source == "fallback" and res.model_steps == 0
    assert all(e["source"] == "fallback" for e in steps(log))
    assert [e["tool"] for e in steps(log)][-1] == "finish"
    assert any(m[0] == "drive" for m in rt.moves) and any(m[0] == "approach" for m in rt.moves)
    rng, brg = sim.rel(0)
    assert rng <= 0.45 and abs(brg) <= 10


def test_two_invalid_replies_switch_to_the_fallback_for_the_rest_of_the_goal():
    sim = Sim(BOUNDS, walls=[WALL], objects=[RED])
    model = ScriptedModel(("look", {}), (None, "not a tool call"))
    loop, _, log = make_loop(sim, model)
    res = asyncio.run(loop.run())
    s = steps(log)
    assert s[0]["source"] == "model" and all(e["source"] == "fallback" for e in s[1:])
    assert [e for e in log if e["kind"] == "agent_switch"][0]["step"] == 2
    assert res.status == agent_loop.FOUND and res.source == "fallback" and res.switched_at == 2
    assert len(model.turns) == 2                               # never asked again after the switch


def test_with_only_a_green_box_the_fallback_ends_not_found_within_budget_without_touching_it():
    sim = Sim(BOUNDS, walls=[WALL], objects=[GREEN])
    lim = limits()
    loop, rt, log = make_loop(sim, model=None, lim=lim)
    nearest = []
    orig = rt._behave

    async def watched(kind, value, timeout_s):
        out = await orig(kind, value, timeout_s)
        nearest.append(min(math.hypot(sim.x - o["xy"][0], sim.y - o["xy"][1]) for o in sim.objects))
        return out
    rt._behave = watched
    res = asyncio.run(loop.run())
    assert res.status in (agent_loop.NOT_FOUND, agent_loop.ABORTED) and res.elapsed_s <= lim.time_budget_s
    assert not any(m[0] == "approach" for m in rt.moves)
    assert min(nearest) > lim.margin_m
    assert res.steps <= lim.max_steps


def test_a_free_text_goal_without_a_model_gives_up_at_once():
    sim = Sim(BOUNDS)
    loop, rt, _ = make_loop(sim, model=None, mode=tools.GOAL, goal="drive in a square", query=None)
    res = asyncio.run(loop.run())
    assert res.status == agent_loop.NOT_FOUND and "only pursues find goals" in res.reason and rt.moves == []


def test_a_free_text_goal_ends_unverified_with_done_and_a_query_outside_the_goal_is_refused():
    sim = Sim(BOUNDS, objects=[RED])
    model = ScriptedModel(("look", {"query": "blue ball"}), ("look", {"query": "box"}), ("done", {"summary": "saw it"}))
    loop, _, log = make_loop(sim, model, mode=tools.GOAL, goal="is there a red box here?", query=None)
    res = asyncio.run(loop.run())
    s = steps(log)
    assert s[0]["result"]["refused"] == "query_not_in_goal" and "refused" not in s[1]["result"]
    assert res.status == agent_loop.UNVERIFIED and res.summary == "saw it"


# ------------------------------------------------------------------ budgets and cancel


def test_max_steps_ends_the_goal_aborted():
    sim = Sim(BOUNDS, objects=[GREEN])
    lim = limits(max_steps=3)
    model = ScriptedModel(*[("look", {})] * 5)
    loop, _, _ = make_loop(sim, model, lim=lim)
    res = asyncio.run(loop.run())
    assert res.status == agent_loop.ABORTED and res.steps == 3 and "agent.max_steps" in res.reason


def test_a_cancel_stops_the_car():
    sim = Sim(BOUNDS)
    loop, rt, _ = make_loop(sim, model=None)

    async def slow_refresh():
        await asyncio.sleep(10)
    rt.refresh = slow_refresh

    async def main():
        task = asyncio.create_task(loop.run())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(main())
    assert ("stop", None) in rt.moves


# ------------------------------------------------------------------ room to turn (B4 laptop gate run 7)
PIVOT_M = 0.2   # the sim's pivot stops on the bumper with less ahead (the emulator's stopped at 0.10-0.20 m)


def outcomes(log):
    return [(e["tool"], e["result"].get("refused") or e["result"].get("status")) for e in steps(log)]


def test_an_explore_stops_agent_turn_room_m_short_of_what_depth_sees():
    sim = Sim(BOUNDS, pose=(2.6, 1.0, 0.0))                    # the east bound 0.9 m ahead
    rt = SimRuntime(sim, limits())
    out = asyncio.run(rt.explore(0.0, 1.0))
    assert out["status"] == "succeeded" and out["drive"]["achieved"] >= limits().min_drive_m, out
    assert BOUNDS[2] - sim.x >= limits().turn_room_m - 1e-6


def test_a_model_that_drives_up_to_a_wall_is_told_to_back_up_before_it_turns():
    sim = Sim(BOUNDS, pose=(2.6, 1.0, 0.0))
    model = ScriptedModel(("drive", {"m": 0.8}), ("turn", {"deg": 90}), ("drive", {"m": -0.25}), ("turn", {"deg": 90}),
                          ("give_up", {"reason": "test"}))
    loop, rt, log = make_loop(sim, model=model, pivot_room_m=PIVOT_M)
    asyncio.run(loop.run())
    assert outcomes(log)[:4] == [("drive", "succeeded"), ("turn", "no_turn_room"), ("drive", "succeeded"),
                                 ("turn", "succeeded")], outcomes(log)


def test_a_reverse_retraces_what_is_left_of_the_leg_and_never_follows_a_turn():
    sim = Sim(BOUNDS, pose=(1.5, 1.0, 0.0))
    model = ScriptedModel(("drive", {"m": 0.8}), ("drive", {"m": -0.3}), ("drive", {"m": -0.3}), ("drive", {"m": -0.3}),
                          ("drive", {"m": 0.5}), ("turn", {"deg": 90}), ("drive", {"m": -0.3}),
                          ("give_up", {"reason": "test"}))
    loop, rt, log = make_loop(sim, model=model)
    asyncio.run(loop.run())
    assert outcomes(log)[:7] == [("drive", "succeeded"), ("drive", "succeeded"), ("drive", "succeeded"),
                                 ("drive", "blind_reverse"), ("drive", "succeeded"), ("turn", "succeeded"),
                                 ("drive", "blind_reverse")], outcomes(log)


def test_the_fallback_backs_up_along_its_leg_when_it_has_no_room_to_turn():
    from hive_agent.agent import fallback
    from hive_agent.agent.world import Pose, World
    from agent_fakes import snapshot
    lim = limits()
    w = World(cell_m=lim.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.at(Pose(0.8, 0.0, 0.0), 1)
    w.last_forward_m, w.leg_yaw_deg = 0.8, 0.0
    gap = round(lim.turn_room_m - 0.12, 3)
    near = snapshot(clear_m=round(gap + lim.front_offset_m, 3), pose=Pose(0.8, 0.0, 0.0))
    name, args = fallback.next_call(w, near, lim)
    assert name == "drive" and args["m"] == pytest.approx(-max(lim.min_drive_m, round(lim.turn_room_m - gap, 2)))
    roomy = snapshot(clear_m=round(lim.turn_room_m + 0.1 + lim.front_offset_m, 3), pose=Pose(0.8, 0.0, 0.0))
    assert fallback.next_call(w, roomy, lim)[0] == "scan"


def test_without_a_model_the_fallback_finds_the_box_when_pivots_need_room():
    sim = Sim(BOUNDS, walls=[WALL], objects=[RED])
    loop, rt, log = make_loop(sim, model=None, pivot_room_m=PIVOT_M)
    res = asyncio.run(loop.run())
    assert res.status == agent_loop.FOUND and res.source == "fallback", outcomes(log)


def _estop_runtime(monkeypatch, modes):
    """A CarRuntime whose refresh reads the guard modes in turn (then idle) and whose behaviours record the guard mode
    of the latest reading when they start."""
    import itertools
    from hive_agent.agent import runtime as rtm
    from hive_agent.agent.world import Pose, Snapshot
    from agent_fakes import CFG, perception_doc
    started, ticks = [], itertools.count(0.0, 0.1)

    class Rt(rtm.CarRuntime):
        async def refresh(self):
            mode = modes.pop(0) if modes else "idle"
            self.last = Snapshot(0.0, perception_doc(2.0), 0.1, {"behavior": None, "guard_mode": mode},
                                 Pose(0.0, 0.0, 0.0), True, mode)
            return self.last

    async def run(car, kind, value, timeout_s):
        started.append(rt.last.guard_mode)
        return {"status": "succeeded", "achieved": value}
    monkeypatch.setattr(rtm.behavior_port, "run", run)
    monkeypatch.setattr(rtm, "POLL_S", 0.0)
    rt = Rt(None, CFG, limits(), clock=lambda: next(ticks), wall=lambda: 1000.0)
    return rt, started, rtm


def test_a_behaviour_waits_out_the_guards_estop_latch(monkeypatch):
    """B4 laptop gate run 7, c: the skill's start sends an estop (skills/base.py), the cmd guard latches it for 1 s,
    and the fallback's first turn, started inside the latch, was refused guard_estop. A behaviour now starts once the
    guard has left estop."""
    rt, started, _ = _estop_runtime(monkeypatch, ["estop", "estop", "estop", "idle"])
    asyncio.run(rt.refresh())                                   # the step's snapshot: the guard in estop
    assert asyncio.run(rt.turn(45.0))["status"] == "succeeded" and started == ["idle"]


def test_a_lasting_estop_is_waited_at_most_estop_wait_s_and_then_left_to_the_behaviour_node(monkeypatch):
    modes = ["estop"] * 1000
    rt, started, rtm = _estop_runtime(monkeypatch, modes)
    asyncio.run(rt.refresh())
    asyncio.run(rt.turn(45.0))
    assert started == ["estop"]                                 # never bypassed: the node refuses it (guard_estop)
    assert 1000 - len(modes) <= 1 + rtm.ESTOP_WAIT_S / 0.1 + 1  # readings: the step's, then one per clock tick


# ------------------------------------------------------------------ what a step costs (B4 laptop gate run 9, b)


def test_each_history_line_says_how_long_its_step_took():
    """B4 laptop gate run 9, b: the model used its 300 s in 10 steps (explores ~25 s, scans ~45 s, its decisions
    ~1 s) without seeing what a step costs. Each history line now carries the seconds its step took, the decision
    included."""
    import re
    sim = Sim(BOUNDS)
    model = ScriptedModel(("look", {}), ("scan", {"step_deg": 45}), ("give_up", {"reason": "test over"}))
    loop, _, _ = make_loop(sim, model)
    asyncio.run(loop.run())
    obs = json.loads(model.turns[2]["messages"][1]["content"])
    secs = []
    for line in obs["history"]:
        m = re.match(r"^\d+ \[model\] \w+\(.*\) (\d+(?:\.\d+)?) s -> ", line)
        assert m, line
        secs.append(float(m.group(1)))
    assert len(secs) == 2 and secs[1] > secs[0] >= 0, secs
    assert sum(secs) <= obs["elapsed_s"] + 0.1, (secs, obs["elapsed_s"])


def test_the_rules_tell_the_model_how_to_search_and_that_steps_cost_time():
    """B4 laptop gate run 9, b: the model drove off before its first scan, then chose a short-clearance heading over
    a 3.5 m one toward space it had not seen. Run 11, b: told also to go "around the open end of something close", it
    took a 0.6 m heading (a crate) over a 2.5 m one. The rules say how to search, and that a larger scan step takes
    fewer looks; the model still chooses every call."""
    model = ScriptedModel(("give_up", {"reason": "test over"}))
    loop, _, _ = make_loop(Sim(BOUNDS), model)
    asyncio.run(loop.run())
    system = model.turns[0]["messages"][0]["content"]
    for text in ("scan where you stand first", "longest clearance", "not looked at yet", "fewer looks",
                 "scan_step_max_deg", "how long each took", "time_budget_s"):
        assert text in system, text
    assert "open end" not in system


# ------------------------------------------------------------------ a scan's pivots move the robot (B4 gate run 11, c)


def test_the_fallback_does_not_scan_again_after_its_own_pivots_moved_it_into_the_next_cell():
    """B4 laptop gate run 11, c: B3's turn pivots on one wheel, so a scan moves the robot a little; it ended in a new
    0.25 m cell, which had no scan, and the fallback scanned again: three scans (~45 s each) before its first move. A
    scan counts for the robot within one cell size of where it started."""
    sim = Sim(BOUNDS, pose=(1.2, 1.0, 0.0))                     # 0.05 m from the next cell's edge
    loop, rt, log = make_loop(sim, model=None, turn_shift_m=0.03)
    asyncio.run(loop.run())
    assert [t for t, _ in outcomes(log)[:2]] == ["scan", "explore"], outcomes(log)


def test_a_scan_from_farther_than_a_cell_does_not_count():
    from hive_agent.agent.world import Pose, World
    w = World(cell_m=0.25)
    w.at(Pose(1.2, 1.0, 0.0), 0)
    w.scan_from((1.2, 1.0), [(0.0, 2.0)])
    w.at(Pose(1.41, 1.0, 0.0), 1)
    assert w.scan_near() == w.cell(Pose(1.2, 1.0, 0.0))
    w.at(Pose(1.5, 1.0, 0.0), 2)
    assert w.scan_near() is None


def test_a_heading_found_blocked_counts_for_the_scan_in_use_too():
    """An explore whose turn pivots the robot into the next cell and then finds its heading blocked: the heading is
    blocked for the scan the policy chose it from, so the policy does not choose it again from there."""
    from hive_agent.agent.world import Pose, World
    w = World(cell_m=0.25)
    w.at(Pose(1.2, 1.0, 0.0), 0)
    w.scan_from((1.2, 1.0), [(0.0, 2.0), (90.0, 2.0)])
    w.at(Pose(1.26, 1.0, 0.0), 1)
    w.mark_blocked(w.cell(), 0.0)
    w.at(Pose(1.31, 1.0, 0.0), 2)
    assert 0.0 in w.blocked_here()


def test_each_turn_tells_the_model_whether_it_scanned_here():
    sim = Sim(BOUNDS, pose=(1.2, 1.0, 0.0))
    model = ScriptedModel(("scan", {"step_deg": 45}), ("look", {}), ("give_up", {"reason": "test over"}))
    loop, _, _ = make_loop(sim, model, turn_shift_m=0.03)
    asyncio.run(loop.run())
    assert json.loads(model.turns[0]["messages"][1]["content"])["scanned_here"] is False
    assert json.loads(model.turns[1]["messages"][1]["content"])["scanned_here"] is True
    assert "scanned_here" in model.turns[0]["messages"][0]["content"]



def test_a_robot_whose_turn_crept_it_up_to_a_wall_backs_out_and_turns():
    """B4 laptop gate run 12, b, in the sim: a leg toward the east bound, a turn that has room but whose pivot moves
    the robot on toward the bound, then the next turn: refused until the robot backs out (escape), then turned."""
    sim = Sim(BOUNDS, pose=(2.6, 1.0, 0.0))                     # the east bound 0.9 m ahead
    model = ScriptedModel(("drive", {"m": 0.5}), ("turn", {"deg": 20}), ("turn", {"deg": 20}),
                          ("drive", {"m": -0.15}), ("turn", {"deg": 20}), ("drive", {"m": -0.15}),
                          ("give_up", {"reason": "test over"}))
    loop, rt, log = make_loop(sim, model=model, pivot_room_m=PIVOT_M, turn_shift_m=0.15)
    asyncio.run(loop.run())
    assert outcomes(log)[:6] == [("drive", "succeeded"), ("turn", "succeeded"), ("turn", "no_turn_room"),
                                 ("drive", "succeeded"), ("turn", "succeeded"), ("drive", "blind_reverse")], \
        outcomes(log)



# ------------------------------------------------------- search toward space no look has seen (B4 gate run 12, c)

# The B4 gate's scene (arena/arena.laptop.yaml, scripts/b4_selfcheck.sh) in the odometry frame: the car starts at arena
# (2.0, 2.5) facing +x; the divider x 1.2, y 2.1-3.0; crate_1 (2.6, 2.05) 0.30 x 0.20; post_1 (2.4, 1.0); the other
# emulated cars parked on their start poses (the emulator holds every car of fleet.laptop.yaml): lidar_01 (0.55, 1.5),
# gripper_01 (0.55, 0.55), each about 0.27 x 0.17 m; the block hidden at (0.6, 2.6).
GATE_BOUNDS = (-2.0, -2.5, 2.0, 0.5)
GATE_WALLS = [(-0.82, -0.4, -0.78, 0.5), (0.45, -0.55, 0.75, -0.35), (0.34, -1.56, 0.46, -1.44),
              (-1.61, -1.085, -1.34, -0.915), (-1.61, -2.035, -1.34, -1.865)]
GATE_RED = {"label": "box", "colour": "red", "xy": (-1.4, 0.1)}


def test_without_a_model_the_fallback_finds_the_gate_block_behind_the_divider_in_two_legs():
    """B4 laptop gate run 12, c: the fallback explored along the most open heading, which is where its scans had
    already looked: six scans over the east and south of the arena, never around the divider. It now explores toward
    the ground no look has seen yet."""
    sim = Sim(GATE_BOUNDS, walls=GATE_WALLS, objects=[GATE_RED])
    for deg in range(0, 360, 15):                              # hidden from the start, whichever way the car faces
        sim.yaw = math.radians(deg)
        assert not sim.visible(0), deg
    sim.yaw = 0.0
    loop, rt, log = make_loop(sim, model=None)
    res = asyncio.run(loop.run())
    assert res.status == agent_loop.FOUND and res.source == "fallback", (res, outcomes(log))
    used = [e["tool"] for e in steps(log)]
    assert used.count("explore") <= 2 and used.count("scan") <= 3, outcomes(log)   # was east, back west, then south
    assert ("approach", "stopped") not in outcomes(log), outcomes(log)


def test_a_look_marks_the_ground_it_saw_and_where_depth_found_an_obstacle():
    from hive_agent.agent.world import Pose, World
    w = World(cell_m=0.25)
    w.at(Pose(0.1, 0.1, 0.0), 0)
    w.viewed(Pose(0.1, 0.1, 0.0), [{"bearing_deg": 0.0, "nearest_m": 1.0, "floor_seen_m": 0.9},
                                    {"bearing_deg": 30.0, "nearest_m": None, "floor_seen_m": 3.0},
                                    {"bearing_deg": -30.0, "nearest_m": None, "floor_seen_m": None}], reach_m=2.0)
    assert {(0, 0), (2, 0), (4, 0)} <= w.seen and (4, 0) in w.hits and (5, 0) not in w.seen
    assert (7, 4) in w.seen and (8, 5) not in w.seen          # the 30 deg sector, out to reach_m 2.0 only
    assert not any(c[1] < 0 for c in w.seen)                   # the -30 deg sector measured nothing
    assert limits().seen_m == policy_value("agent.seen_m")


def test_what_a_scan_could_newly_see_stops_at_obstacles_and_at_the_mission_radius():
    from hive_agent.agent.world import Pose, World
    w = World(cell_m=0.25)
    w.at(Pose(0.1, 0.1, 0.0), 0)
    everything = w.unseen_from(0.1, 0.1, 1.0)
    w.hits.update({(2, j) for j in range(-6, 7)})               # a wall 0.5-0.75 m east
    walled = w.unseen_from(0.1, 0.1, 1.0)
    assert 0 < walled < everything
    assert w.unseen_from(0.1, 0.1, 1.0, radius_m=0.4) < walled
    w.viewed(Pose(0.1, 0.1, 0.0), [{"bearing_deg": float(b), "nearest_m": None, "floor_seen_m": 3.0}
                                    for b in range(0, 360, 2)], reach_m=2.0)
    assert w.unseen_from(0.1, 0.1, 1.0) == 0


def test_with_no_open_heading_the_fallback_backs_along_its_leg_before_it_gives_up():
    """B4 laptop gate run 12, c: a leg ended beside a wall, the scan's first turn stopped on the bumper, its one
    heading had no room, and the fallback gave up with the 0.9 m leg it had just driven still behind it."""
    from hive_agent.agent import fallback
    from hive_agent.agent.world import Pose, World
    from agent_fakes import snapshot
    lim = limits()
    w = World(cell_m=lim.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.at(Pose(0.9, 0.0, 0.0), 1)
    w.drove(0.9)
    w.at(Pose(0.9, 0.0, 0.0), 2)
    w.scan_from((0.9, 0.0), [(0.0, 0.35)])
    snap = snapshot(clear_m=0.35, pose=Pose(0.9, 0.0, 0.0))
    assert fallback.next_call(w, snap, lim) == ("drive", {"m": -0.9})
    w.reversed(-0.9)
    assert fallback.next_call(w, snap, lim)[0] == "give_up"


def test_after_a_scan_the_model_sees_each_open_heading_and_the_unseen_ground_it_leads_to():
    sim = Sim(GATE_BOUNDS, walls=GATE_WALLS, objects=[GATE_RED])
    model = ScriptedModel(("scan", {"step_deg": 45}), ("give_up", {"reason": "test over"}))
    loop, _, _ = make_loop(sim, model)
    asyncio.run(loop.run())
    assert json.loads(model.turns[0]["messages"][1]["content"])["explore_leads"] == []
    leads = json.loads(model.turns[1]["messages"][1]["content"])["explore_leads"]
    assert leads and all({"heading_deg", "room_m", "new_cells"} <= set(lead) for lead in leads), leads
    assert len({lead["new_cells"] for lead in leads}) > 1, leads
    system = model.turns[0]["messages"][0]["content"]
    assert "explore_leads" in system and "new_cells" in system and "seen_m" in system


def policy_value(key):
    from agent_fakes import policy
    return policy().value(key)



def test_a_scan_counts_where_it_ended_too_when_its_pivots_carried_the_robot_off():
    """Each pivot moved the robot 0.06 m the same way: 0.42 m over a scan, past one cell from where it started, and
    the fallback scanned again, and again, to agent.max_steps. A scan counts near where it ended as well."""
    sim = Sim(BOUNDS, pose=(1.2, 1.0, 0.0))
    loop, rt, log = make_loop(sim, model=None, turn_shift_m=0.06)
    asyncio.run(loop.run())
    assert [t for t, _ in outcomes(log)[:2]] == ["scan", "explore"], outcomes(log)



# ------------------------------------------- a seen object whose line clips an obstacle (B4 gate run 15, c)

CLIP_WALL = (0.55, 0.15, 0.65, 1.2)     # its lower end 0.02 m off the straight line from the start to CLIP_RED
CLIP_RED = {"label": "box", "colour": "red", "xy": (1.4, 0.3)}


def test_without_a_model_the_fallback_detours_when_the_line_to_the_object_clips_an_obstacle():
    """B4 laptop gate run 15, c: the fallback found the block past the divider's end, but the straight line to it
    clipped that end: the approach stopped on the bumper 0.88 m short, the next was refused (an obstacle 0.13 m
    ahead) and it gave up. It now checks depth along the line first and detours to the clearer side, then faces
    where it saw the object and looks again."""
    sim = Sim(BOUNDS, walls=[CLIP_WALL], objects=[CLIP_RED])
    assert sim.visible(0)
    loop, rt, log = make_loop(sim, model=None)
    res = asyncio.run(loop.run())
    assert res.status == agent_loop.FOUND, outcomes(log)
    used = [t for t, _ in outcomes(log)]
    assert "explore" in used[:used.index("approach")], outcomes(log)
    assert ("approach", "stopped") not in outcomes(log), outcomes(log)


def test_refused_approaches_do_not_count_toward_giving_up():
    """B4 laptop gate run 15, c: '3 approaches did not end within stop distance', but one was refused (no
    perception state read) and one refused blocked: only one had run."""
    from hive_agent.agent import fallback
    from hive_agent.agent.world import Pose, World
    from agent_fakes import snapshot
    lim = limits()
    w = World(cell_m=lim.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    for k in (1, 2, 3):
        w.steps.append((k, "fallback", "approach", {"detection_id": "d1", "stop_m": 0.35},
                        {"refused": "perception_stale", "message": "no perception state read"}))
    w.saw([{"id": "d9", "label": "box", "bearing_deg": 0.0, "range_m": 1.5, "passes": True}], 4)
    assert fallback.next_call(w, snapshot(clear_m=3.0), lim)[0] == "approach"


def test_an_approach_that_kept_its_heading_is_a_leg_a_reverse_may_retrace():
    """After an approach the bumper stopped short, the robot could neither back up (no leg) nor turn (no room)."""
    from hive_agent.agent.world import Pose, World
    w = World(cell_m=0.25)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.approached(10.0)
    w.at(Pose(0.6, 0.05, math.radians(4.0)), 1)
    assert w.last_forward_m == pytest.approx(math.hypot(0.6, 0.05)) and w.leg_yaw_deg == pytest.approx(4.0)
    w.approached(10.0)
    w.at(Pose(0.9, 0.5, math.radians(40.0)), 2)
    assert w.last_forward_m == 0.0



def test_an_explore_whose_turn_stopped_counts_its_heading_as_blocked_from_here():
    """B4 laptop gate run 16, c: an explore's turn stopped on the bumper (the front 0.08 m from an obstacle), the
    explore failed, and the fallback asked for the same explore 15 times, to agent.max_steps."""
    sim = Sim(BOUNDS, walls=[(1.3, 0.5, 1.4, 1.5)], pose=(1.0, 1.0, 0.0))   # 0.3 m ahead: a pivot stops at once
    model = ScriptedModel(("explore", {"heading_deg": -70, "max_m": 0.5}),
                          ("explore", {"heading_deg": -70, "max_m": 0.5}), ("give_up", {"reason": "test over"}))
    loop, rt, log = make_loop(sim, model=model, pivot_room_m=0.35)
    asyncio.run(loop.run())
    assert outcomes(log)[:2] == [("explore", "failed"), ("explore", "blocked")], outcomes(log)



# ----------------------------------------------- where a scan has room, and a scan cut short (B4 gate runs 16-18, c)


def _world_with_scan(lim, headings, hits=()):
    from hive_agent.agent.world import Pose, World
    w = World(cell_m=lim.cell_m)
    w.at(Pose(0.0, 0.0, 0.0), 0)
    w.scan_from((0.0, 0.0), headings)
    w.hit_points.extend(hits)
    return w


def test_a_lead_ends_where_a_scan_has_room_to_turn():
    """B4 laptop gate runs 16-18, c: leads ended in the gap between the parked lidar car and the divider's end; the
    scans there stopped on the bumper after a look or two. A lead's leg now ends where every obstacle depth has found
    is at least agent.turn_room_m plus half a cell away (shortened along its heading), or the lead is left out."""
    from hive_agent.agent import fallback
    lim = limits()
    need = lim.turn_room_m + lim.cell_m / 2
    w = _world_with_scan(lim, [(0.0, 3.0), (90.0, 3.0)], hits=[(1.0, 0.3)])
    lead = next(x for x in fallback.leads(w, lim) if x["heading_deg"] == 0.0)
    assert 0.5 < lead["room_m"] < 1.0 and math.hypot(1.0 - lead["room_m"], 0.3) >= need, lead
    side = next(x for x in fallback.leads(w, lim) if x["heading_deg"] == 90.0)
    assert side["room_m"] == min(lim.explore_room(3.0), lim.explore_max_m), side   # nothing near its end
    assert w.clearance(0.0, 0.0) == pytest.approx(math.hypot(1.0, 0.3))


def test_a_lead_shorter_than_a_cell_is_left_out():
    """Run 18, c: after a cut scan the fallback crept 0.06 m, 0.06 m, 0.02 m along the one heading it had."""
    from hive_agent.agent import fallback
    lim = limits()
    room_of = lim.explore_room
    clear = next(c / 100 for c in range(30, 300) if lim.cell_m / 2 < room_of(c / 100) < lim.cell_m)
    w = _world_with_scan(lim, [(0.0, clear)])
    assert fallback.leads(w, lim) == []


def test_a_scan_cut_short_by_a_failed_turn_is_tried_once_more():
    """Run 18, c: a scan's first turn failed (vo_lost), leaving one heading; the fallback explored that heading, not
    the place. A scan cut short by a failed turn is scanned again once (a stopped turn, the bumper, is the place)."""
    from hive_agent.agent import fallback
    from agent_fakes import snapshot
    lim = limits()
    w = _world_with_scan(lim, [(-104.8, 0.47)])
    cut = {"status": "stopped", "reason": "turn 1 of 7 ended failed: vo_lost", "headings": []}
    w.steps.append((1, "fallback", "scan", {"step_deg": 45}, cut))
    snap = snapshot(clear_m=3.0)
    assert fallback.next_call(w, snap, lim)[0] == "scan"
    w.steps.append((2, "fallback", "scan", {"step_deg": 45}, cut))
    assert fallback.next_call(w, snap, lim)[0] != "scan"
    w.steps[-1] = (2, "fallback", "scan", {"step_deg": 45},
                   {"status": "stopped", "reason": "turn 1 of 7 ended stopped: bumper", "headings": []})
    w.steps.pop(0)
    assert fallback.next_call(w, snap, lim)[0] != "scan"
