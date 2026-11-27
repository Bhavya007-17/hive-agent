"""Elapsed bounds (A9 timeouts gate): base.elapsed_bound is run_skill's A4 deadline; map_area.elapsed_bound is the
worst case of map_area's own loop on a profile's arena. Every step counts at its timeout, every plan adds
LOCAL_STEP_S, every LLM choice its timeout. Numbers are the laptop bodies' (localization and robot_pose at 5 Hz,
freshness 5 periods: 1000 ms a read) on the laptop arena's map_area policy (path 10 s, nav 60 s, 10 probes)."""
import re

import pytest

from hive_agent.skills import base, map_area, registry, step_plan as sp
from test_map_area import LIDAR, _arena_text, env_of, write_arena


def arena(root, **policy):
    text = _arena_text()
    for key, value in policy.items():
        text, n = re.subn(rf"(\n    {key}: )[0-9.]+", rf"\g<1>{value}", text)
        assert n == 1, key
    write_arena(root, text)
    return root


def view_env(root, robot=LIDAR):
    env = env_of(root, robot)
    return env, env.view()


@pytest.mark.parametrize("step, seconds", [
    ({"id": "r", "primitive": "read", "args": {"sensor": "lidar", "timeout_ms": 695}}, 0.695),
    ({"id": "s", "primitive": "save_map", "args": {"name": "map_0"}}, base.SAVE_MAP_TIMEOUT_S),
    ({"id": "b", "primitive": "timed_move", "args": {"v": -0.15, "w": 0.0, "duration_s": 2.0}},
     2.0 + base.TIMED_MOVE_SETTLE_S),
    ({"id": "c", "primitive": "classify", "args": {"check": "localization"}}, 0.0),
    ({"id": "k", "primitive": "choose", "args": {"candidate": "c0_1"}}, 0.0),
])
def test_a_step_counts_at_its_own_timeout(step, seconds):
    assert base.step_seconds(step) == pytest.approx(seconds)


def test_a_plan_adds_the_local_step_allowance():
    steps = [{"id": "a", "primitive": "read", "args": {"timeout_ms": 1000}},
             {"id": "b", "primitive": "save_map", "args": {"name": "m"}}]
    assert base.plan_seconds(steps) == pytest.approx(1.0 + 30.0 + base.LOCAL_STEP_S)


def test_the_a4_bound_is_run_skills_deadline_formula(tmp_path):
    env, view = view_env(arena(tmp_path / "repo"))
    skill = registry.SKILLS["scan_route"]
    run = base.Run(env, {"route_id": "pickup_corridor"}, "a-1", "r-1", view, None, None)
    plan = skill.plan(run, "template", "bound")
    p = sum(s.args.get("timeout_ms", 0) for s in plan.steps) / 1000 + base.LOCAL_STEP_S
    assert base.plan_seconds(plan.steps) == pytest.approx(p)
    assert base.elapsed_bound(plan, 1) == pytest.approx(2 * p + 1 * (base.REREAD_WAIT_S + 30.0))
    assert base.elapsed_bound(plan, 0) == pytest.approx(p)


def test_map_area_bound_is_the_time_budget_plus_the_worst_tail_and_the_final_save(tmp_path):
    env, view = view_env(arena(tmp_path / "repo", time_budget_s=300))
    # after the loop's last passing check: probes 2 + 10 x 10, explore choice 30, go 2 + 10 + 60, recovery look
    # 2 + 1 + 1 + 30, recovery choice 30 (three plans: 3 x 2 s); then the final save 30 + 2
    tail = (102 + 2) + 30 + (72 + 2) + (34 + 2) + 30
    assert map_area.elapsed_bound(env, view, "arena") == pytest.approx(300 + tail + 32)
    assert map_area.elapsed_bound(env, view, "arena") == pytest.approx(606.0)


def test_map_area_bound_moves_with_the_budget_and_the_probes(tmp_path):
    env, view = view_env(arena(tmp_path / "a", time_budget_s=150))
    env4, view4 = view_env(arena(tmp_path / "b", time_budget_s=150, max_probes=4))
    assert map_area.elapsed_bound(env, view, "arena") == pytest.approx(456.0)
    assert map_area.elapsed_bound(env4, view4, "arena") == pytest.approx(456.0 - 6 * 10.0)


def test_map_area_bound_refuses_what_the_skill_refuses(tmp_path):
    env, view = view_env(arena(tmp_path / "repo"))
    with pytest.raises(base.StepFailure, match="not in perception.map_area.areas"):
        map_area.elapsed_bound(env, view, "kitchen")
    cam, cam_view = view_env(tmp_path / "repo", robot="camera_01")
    with pytest.raises(base.StepFailure) as err:
        map_area.elapsed_bound(cam, cam_view, "arena")
    assert err.value.code == "not_ready"


def test_the_bound_steps_are_the_steps_the_attempt_runs(tmp_path):
    """The bound is built from the same step builders the attempt publishes (no copy of the plan)."""
    env, view = view_env(arena(tmp_path / "repo"))
    setup = map_area.setup_of(env, view, "arena")
    loc = map_area.loc_steps(env, view, setup)
    assert [s["primitive"] for s in loc] == ["check_fresh", "read", "classify"]
    look = map_area.look_steps(env, view, setup, 3)
    assert [s["id"] for s in look] == ["fresh_loc", "loc", "loc_ok", "fresh_pose", "pose", "save"]
    assert look[-1]["args"] == {"name": "map_3"}
    probes = map_area.probe_steps(env, view, setup, [("c0_1", 1.0, 2.0, 0.5)])
    assert probes[-1] == {"id": "probe_c0_1", "primitive": "path_check",
                          "args": {"x": 1.0, "y": 2.0, "yaw": 0.5, "timeout_ms": 10000}}
    assert [s["primitive"] for s in map_area.goal_steps(setup, {"x": 1.0, "y": 2.0, "yaw": 0.5})] == \
        ["path_check", "nav_goal"]
    assert map_area.back_step(setup)["args"] == {"v": -0.15, "w": 0.0, "duration_s": 2.0}
    for steps in (loc, look, probes):
        assert all(s["primitive"] in sp.LOCAL_STEPS or s["primitive"] in map_area.PRIMITIVES for s in steps)
