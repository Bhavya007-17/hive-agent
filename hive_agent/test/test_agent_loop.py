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
              query="red box"):
    lim = lim or limits()
    rt = SimRuntime(sim, lim)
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
