"""map_area(area_id) through its runner, with a fake car on the nav stack and SLAM (MapWorld: localization_state,
robot_pose, path_check / nav_goal missions, and save_map missions that write the next saved pilot map), the real
laptop lidar_01 body and a temp arena (the real perception section). Refusals first: params, prechecks, a lost or
changed localization, a map that is not saved, a candidate whose path_check fails, an LLM id we did not offer, a
failed goal and its recovery (budget 2), coverage that stays below the target, the time budget; then the mapped
area with its result and its area_mapped observation (observations_json, A9), and the cancel
finalizer's partial map."""
import asyncio
import dataclasses
import json
import math
import shutil
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from hive_agent.act.agenticros import SERVICE_UNAVAILABLE, AgenticRosError, MissionResult
from hive_agent.body import load_body
from hive_agent.core import outcome as oc
from hive_agent.core.health import HealthView, LocalizationState
from hive_agent.core.skills import SkillContext
from hive_agent.llm import client as llm
from hive_agent.skills import base, map_area, registry
from hive_agent.skills.mapping import grid as gd
from test_navigate import CFG, EPOCH, POSE_TOPIC, STATE_TOPIC, pose_msg, reply, state_msg

REPO = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data" / "a7_maps"
LIDAR, CAMERA = "lidar_01", "camera_01"
START = (1.0, 1.5, 0.0)   # on the pilot start map m0 the 0.3 m strip behind it is known free: a back-off is offered
WALL = (0.55, 1.5, 0.0)   # on m0 the west wall lies in the strip behind it: no back-off
PARAMS = MappingProxyType({"area_id": "arena"})  # read-only, as core/envelope.py hands params over
ARENA = gd.Area(0.0, 0.0, 4.0, 3.0)
SAVED = MissionResult(status="ok", summary="FAKE", steps=({"id": "x", "status": "ok",
                                                           "outputs": {"success": True, "result": 0}},), raw={})


def nav_answer(status="ok", step_status="ok", poses=None, **outputs):
    out = {"success": True, "goal_status": 4, "error_code": 0, "error_msg": ""}
    if poses is not None:
        out["path"] = {"header": {"frame_id": "map"}, "poses": poses}
    out.update(outputs)
    return MissionResult(status=status, summary="FAKE", steps=({"id": "x", "status": step_status, "outputs": out},),
                         raw={})


def nav_failed(code):
    return nav_answer(status="error", step_status="error", success=False, goal_status=6, error_code=code)


BLOCKED, NO_PATH = nav_failed(105), nav_failed(207)  # FollowPath NO_VALID_CONTROL; ComputePathToPose NO_VALID_PATH


def _goal_of(inputs):
    pose = (inputs["goal"].get("pose") or inputs["goal"]["goal"])["pose"]
    q = pose["orientation"]
    return pose["position"]["x"], pose["position"]["y"], math.atan2(2 * q["w"] * q["z"], 1 - 2 * q["z"] * q["z"])


class MapWorld:
    """A car on the nav stack with SLAM. save_map writes the next of `maps` (saved pilot maps; the last one stays)
    under the requested name, or answers from `saves`. robot_pose: a new stamp on every read, at the car's pose.
    localization_state: `states` in read order (the last one stays). path_check / nav_goal: answers from `paths` /
    `navs` (default: a straight path from the car, an arrival that moves the car to the goal); "hang" blocks until
    cancelled. A timed_move on the guard's timed input moves the car v * duration_s along its heading."""

    def __init__(self, maps=("m0", "m3"), states=None, paths=None, navs=None, saves=None, at=START):
        self.maps, self.states = list(maps), list(states or [state_msg()])
        self.paths, self.navs, self.saves = list(paths or []), list(navs or []), list(saves or [])
        self.at, self.k = at, 0
        self.missions, self.published, self.saved = [], [], []

    async def read(self, topic, mtype, timeout_ms):
        if topic == STATE_TOPIC:
            msg = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        elif topic == POSE_TOPIC:
            self.k += 1
            msg = pose_msg(self.k, *self.at)
        else:
            raise AssertionError(f"map_area read {topic}")
        return SimpleNamespace(message=msg, truncated=False)

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        (step,) = steps
        cap = step["capability"]
        self.missions.append({"capability": cap, "inputs": step["inputs"], "timeout_s": timeout_s,
                              "mission_id": mission_id, "step": step["id"]})
        if cap == "save_map":
            answer = self.saves.pop(0) if self.saves else SAVED
        else:
            queue = self.paths if cap == "path_check" else self.navs
            answer = queue.pop(0) if queue else None
        if answer == "hang":
            await asyncio.sleep(3600)
        if isinstance(answer, BaseException):
            raise answer
        if cap == "save_map":
            if answer is SAVED:
                self._write(Path(step["inputs"]["request"]["name"]["data"]))
        else:
            goal = _goal_of(step["inputs"])
            if answer is None:
                answer = nav_answer(poses=[base.map_pose(*self.at), base.map_pose(*goal)]) \
                    if cap == "path_check" else nav_answer()
            outputs = answer.steps[0]["outputs"]
            if cap == "nav_goal" and answer.status == "ok" and outputs.get("goal_status") == 4:
                self.at = goal
        return mission_id, dataclasses.replace(answer, steps=tuple({**s, "id": step["id"]} for s in answer.steps))

    async def publish(self, topic, mtype, msg):
        data = json.loads(msg["data"])
        self.published.append((topic, data))
        x, y, yaw = self.at
        d = data["v"] * data["duration_s"]
        self.at = (x + d * math.cos(yaw), y + d * math.sin(yaw), yaw)

    def _write(self, name):
        src = self.maps.pop(0) if len(self.maps) > 1 else self.maps[0]
        shutil.copyfile(DATA / f"{src}.pgm", f"{name}.pgm")
        text = (DATA / f"{src}.yaml").read_text(encoding="utf-8")
        assert text.count(f"image: {src}.pgm") == 1
        Path(f"{name}.yaml").write_text(text.replace(f"image: {src}.pgm", f"image: {name.name}.pgm"),
                                        encoding="utf-8")
        self.saved.append((name.name, src))

    def capabilities(self):
        return [m["capability"] for m in self.missions]


def _arena_text():
    return (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]


def write_arena(root, text):
    (root / "arena").mkdir(parents=True, exist_ok=True)
    (root / "arena" / "arena.laptop.yaml").write_text(text.rstrip("\n") + "\n", encoding="utf-8")


def edited(old, new):
    text = _arena_text()
    assert text.count(old) == 1, old
    return text.replace(old, new)


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    write_arena(r, _arena_text())
    return r


def env_of(root, robot=LIDAR, profile="laptop", config=None, transport=None):
    body = load_body(REPO / "robots", robot, profile)
    return base.SkillEnv(robot_id=robot, body=body, profile=profile, root=root, llm_config=config,
                         llm_transport=transport)


def context(car, attempt="1.t1.a1-test"):
    plans, progress, locations = [], [], []
    ctx = SkillContext(progress.append, car, attempt_id=attempt, run_id="run-test", publish_plan=plans.append,
                       health=lambda: {"problems": []}, set_location=locations.append)
    return ctx, plans, progress, locations


def log_of(env, attempt="1.t1.a1-test"):
    return [json.loads(line) for line in
            (env.runs_dir / "run-test" / f"{attempt}.jsonl").read_text(encoding="utf-8").splitlines()]


def run(env, car, params=PARAMS):
    ctx, plans, progress, locations = context(car)
    out = asyncio.run(registry.table(env)["map_area"][1](ctx, params))
    return SimpleNamespace(out=out, plans=plans, progress=progress, locations=locations, log=log_of(env), ctx=ctx)


def health(localization=LocalizationState(True, EPOCH, 0.05), error=""):
    return HealthView((), "idle", frozenset({"lidar"}), localization, error)


def precheck(env, params=PARAMS, view=None):
    return registry.table(env)["map_area"][2](params, view or health())


def llm_says(*replies):
    """An LLM transport answering `replies` in order (the last one stays); calls records each request body."""
    queue, calls = list(replies), []

    def transport(config, path, body, timeout):
        calls.append(body)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return transport, calls


def kinds(r, kind):
    return [line for line in r.log if line["kind"] == kind]


def plan_steps(plan):
    return [(s["id"], s["primitive"]) for s in plan["steps"]]


# ------------------------------------------------------------------ params, table, prechecks (refusals first)


@pytest.mark.parametrize("params", [{}, {"area_id": "arena", "x": 1}, {"area_id": "Arena"}, {"area_id": 3},
                                    {"area_id": None}, {"area": "arena"}])
def test_params_are_exact(params):
    assert map_area.MapArea().params_problem(params) is not None


def test_good_params_pass():
    assert map_area.MapArea().params_problem({"area_id": "arena"}) is None
    # the envelope hands params over read-only (core/envelope.py): the first live goal was refused bad_params
    assert map_area.MapArea().params_problem(MappingProxyType({"area_id": "arena"})) is None


def test_only_a_body_that_declares_map_area_serves_it(root):
    assert "map_area" not in registry.table(env_of(root, CAMERA))
    assert "map_area" in registry.table(env_of(root, LIDAR))


@pytest.mark.parametrize("text, words", [
    (lambda: _arena_text().split("\n  map_area:\n")[0], "no perception.map_area"),
    (lambda: edited("backoff_speed_mps: 0.15", "backoff_speed_mps: 0.5"), "exceeds the body's v_max_mps"),
    (lambda: edited("backoff_speed_mps: 0.15", "backoff_speed_mps: 0.05"), "the guard's timed maximum"),
])
def test_precheck_refuses_a_profile_without_a_usable_map_area(root, text, words):
    write_arena(root, text())
    problem = precheck(env_of(root))
    assert problem is not None and problem[0] == "not_ready" and words in problem[1], problem


def test_precheck_refuses_an_area_that_is_not_set_up(root):
    problem = precheck(env_of(root), {"area_id": "yard"})
    assert problem[0] == "not_ready" and "yard is not in perception.map_area.areas (arena)" in problem[1], problem


def test_precheck_refuses_an_unknown_footprint(root, tmp_path):
    """A body without a footprint is refused: never a default number. (B3: the real cars' footprints come from their
    URDFs; this copy of robots/ leaves lidar_01's length unknown.)"""
    import yaml
    robots = tmp_path / "robots"
    shutil.copytree(REPO / "robots", robots)
    path = robots / f"{LIDAR}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["body"] = {**data["body"], "length_m": {"value": None, "evidence": {"class": "unknown"}}}
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    env = base.SkillEnv(robot_id=LIDAR, body=load_body(robots, LIDAR, "desktop"), profile="desktop", root=root,
                        llm_config=None, llm_transport=None)
    problem = precheck(env)
    assert problem[0] == "not_ready" and "body.length_m" in problem[1] and "unknown" in problem[1], problem


@pytest.mark.parametrize("state, words", [
    (None, "no localization"),
    (LocalizationState(False, EPOCH, None), "not ok"),
])
def test_precheck_refuses_a_car_that_is_not_localized(root, state, words):
    problem = precheck(env_of(root), view=health(localization=state, error="no snapshot"))
    assert problem[0] == "LOCALIZATION_INVALID" and words in problem[1], problem


def test_precheck_passes_with_a_map_area_a_footprint_and_localization(root):
    assert precheck(env_of(root)) is None
    assert precheck(env_of(root), view=health(LocalizationState(True, 9, 0.1))) is None  # any epoch: SLAM maps anew


def test_the_lidar_body_requires_what_map_area_runs():
    requires = load_body(REPO / "robots", LIDAR, "desktop").skills["map_area"]
    assert set(map_area.PRIMITIVES) <= set(requires) and "lidar.range_max_m" in requires


# ------------------------------------------------------------------ refusals at run time


def test_an_area_gone_at_run_time_fails_without_a_mission(root):
    env, car = env_of(root), MapWorld()
    write_arena(root, _arena_text().split("\n  map_area:\n")[0])
    r = run(env, car)
    assert r.out.status == "failed" and r.out.error["code"] == "not_ready" and car.missions == []


@pytest.mark.parametrize("states, words", [
    ([state_msg(ok=False)], "not ok"),
    ([state_msg(), state_msg(), state_msg(epoch=EPOCH + 1)], "epoch"),
])
def test_a_lost_or_new_localization_ends_the_attempt_before_a_goal(root, states, words):
    car = MapWorld(states=states, maps=("m0",))
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID", r.out
    assert words in r.out.error["message"]
    assert "nav_goal" not in car.capabilities()
    assert r.out.result["goals_sent"] == 0 and "observation" not in r.out.result


def test_a_new_epoch_after_a_goal_ends_the_attempt(root):
    """the first look, the probe and the go plan read localization twice each; the second look reads the new epoch."""
    car = MapWorld(states=[state_msg()] * 6 + [state_msg(epoch=EPOCH + 1)], maps=("m0",))
    r = run(env_of(root), car)
    assert r.out.error["code"] == "LOCALIZATION_INVALID" and "epoch" in r.out.error["message"]
    assert r.out.result["goals_sent"] == 1 and car.capabilities().count("nav_goal") == 1


@pytest.mark.parametrize("answer", [
    SAVED.__class__(status="ok", summary="FAKE", steps=({"id": "x", "status": "ok",
                                                        "outputs": {"success": True, "result": 1}},), raw={}),
    AgenticRosError(SERVICE_UNAVAILABLE, "run_mission", "no server"),
])
def test_a_map_that_is_not_saved_is_map_not_saved_and_sends_no_goal(root, answer):
    car = MapWorld(saves=[answer] * 3)
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] in ("MAP_NOT_SAVED", SERVICE_UNAVAILABLE), r.out
    assert "nav_goal" not in car.capabilities() and "path_check" not in car.capabilities()
    assert r.out.result["map_ref"] is None and r.out.result["coverage"] is None  # unknown is never a number


def test_a_saved_map_file_that_is_missing_is_map_not_saved(root):
    car = MapWorld()
    car._write = lambda name: None  # save_map answers success but writes nothing on this machine
    r = run(env_of(root), car)
    assert r.out.error["code"] == "MAP_NOT_SAVED" and "no map file" in r.out.error["message"]
    assert "nav_goal" not in car.capabilities()


def test_a_candidate_whose_path_check_fails_is_rejected_and_never_offered(root):
    car = MapWorld(paths=[NO_PATH])
    r = run(env_of(root), car)
    (first, *_) = kinds(r, "candidates")
    no_path = [c for c in first["rejected"] if c["reason"] == "no_path"]
    assert len(no_path) == 1
    offered = [o["option_id"] for o in kinds(r, "explore_options")[0]["options"]]
    assert no_path[0]["id"] not in offered and offered
    goals = [_goal_of(m["inputs"])[:2] for m in car.missions if m["capability"] == "nav_goal"]
    assert (no_path[0]["x"], no_path[0]["y"]) not in [(round(x, 3), round(y, 3)) for x, y in goals]


def test_every_goal_is_a_path_checked_offered_candidate(root):
    car = MapWorld(maps=("m0", "m0", "m3"))
    r = run(env_of(root), car)
    offered = {o["id"]: o for line in kinds(r, "explore_options") for o in line["candidates"]}
    for plan in r.plans:
        steps = plan["steps"]
        for i, step in enumerate(steps):
            if step["primitive"] != "nav_goal":
                continue
            check = steps[i - 1]
            assert check["primitive"] == "path_check" and {k: check["args"][k] for k in ("x", "y", "yaw")} == \
                {k: step["args"][k] for k in ("x", "y", "yaw")}
            chosen = next(s for s in steps if s["primitive"] == "choose")["args"]["candidate"]
            assert (offered[chosen]["x"], offered[chosen]["y"]) == (step["args"]["x"], step["args"]["y"])


# ------------------------------------------------------------------ the choice


def test_without_an_llm_the_fallback_picks_the_best_gain_per_path_and_the_plan_says_template(root):
    car = MapWorld()
    r = run(env_of(root), car)
    options = kinds(r, "explore_options")[0]
    best = max(options["candidates"], key=lambda c: (c["est_gain"] / (1 + c["path_len_m"]), [-ord(ch) for ch in
                                                                                              c["id"]]))
    (choice,) = kinds(r, "explore_choice")
    assert choice["option_id"] == best["id"] == options["fallback"] and choice["source"] == "fallback"
    go = [p for p in r.plans if any(s["primitive"] == "nav_goal" for s in p["steps"])]
    assert [p["planner"] for p in go] == ["template"]
    step = go[0]["steps"][0]
    assert step["primitive"] == "choose" and step["args"]["candidate"] == best["id"]
    assert step["args"]["source"] == "fallback" and step["args"]["rationale"]


def test_the_llm_picks_one_of_our_candidates_and_its_rationale_is_in_the_plan(root):
    transport, calls = llm_says(reply("c0_5", "the north-west corner is the largest unknown region"))
    env, car = env_of(root, config=CFG, transport=transport), MapWorld()
    r = run(env, car)
    (choice,) = kinds(r, "explore_choice")
    assert choice["option_id"] == "c0_5" and choice["source"] == "llm"
    go = [p for p in r.plans if any(s["primitive"] == "nav_goal" for s in p["steps"])]
    assert [p["planner"] for p in go] == ["llm"]
    assert "the north-west corner is the largest unknown region" in go[0]["rationale"]
    args = go[0]["steps"][0]["args"]
    assert args == {**args, "candidate": "c0_5", "source": "llm",
                    "rationale": "the north-west corner is the largest unknown region"}
    system, user = calls[0]["messages"][0]["content"], json.loads(calls[0]["messages"][-1]["content"])
    assert "exploration chooser" in system
    assert {"coverage", "failures", "body", "elapsed_s"} <= set(user["context"])
    assert [o["option_id"] for o in user["options"]] == [c["id"] for c in kinds(r, "explore_options")[0]["candidates"]]


def test_an_llm_id_we_did_not_offer_falls_back(root):
    transport, _ = llm_says(reply("c9_9", "a better pose I made up"))
    r = run(env_of(root, config=CFG, transport=transport), MapWorld())
    (choice,) = kinds(r, "explore_choice")
    assert choice["source"] == "fallback" and choice["option_id"] == kinds(r, "explore_options")[0]["fallback"]
    go = [p for p in r.plans if any(s["primitive"] == "nav_goal" for s in p["steps"])]
    assert [p["planner"] for p in go] == ["template"]


# ------------------------------------------------------------------ a failed goal and its recovery


def test_a_failed_goal_marks_the_candidate_and_the_fallback_takes_the_next_one(root):
    car = MapWorld(maps=("m0", "m0", "m3"), navs=[BLOCKED])
    r = run(env_of(root), car)
    assert r.out.status == "succeeded", r.out
    (opts,) = kinds(r, "options")
    assert [o["option_id"] for o in opts["options"]] == [map_area.NEXT, map_area.BACK_OFF, map_area.STOP]
    assert opts["fallback"] == map_area.NEXT
    (failed,) = r.out.result["failed_candidates"]
    assert failed["code"] == "route_blocked" and set(failed) == {"id", "x", "y", "code"}
    assert r.out.result["goals_sent"] == 2 and car.capabilities().count("nav_goal") == 2
    second = [m for m in car.missions if m["capability"] == "nav_goal"][1]
    assert _goal_of(second["inputs"])[:2] != (failed["x"], failed["y"])
    assert car.saved[:2] == [("map_0", "m0"), ("map_1", "m0")]  # next_candidate: the recovery look's map


def test_no_back_off_is_offered_where_the_strip_behind_the_car_is_not_known_free(root):
    car = MapWorld(maps=("m0", "m0", "m3"), navs=[BLOCKED], at=WALL)
    r = run(env_of(root), car)
    (opts,) = kinds(r, "options")
    assert [o["option_id"] for o in opts["options"]] == [map_area.NEXT, map_area.STOP]
    assert "occupied" in kinds(r, "backoff")[0]["refused"]


def test_the_llm_backs_off_then_retries_the_same_candidate_once(root):
    transport, _ = llm_says(reply("c0_3", "closest large gain"), reply(map_area.BACK_OFF, "the car touched the wall"),
                            reply("c1_0", "any"))
    car = MapWorld(maps=("m0", "m0", "m3"), navs=[BLOCKED])
    r = run(env_of(root, config=CFG, transport=transport), car)
    assert r.out.status == "succeeded", r.out
    (topic, cmd), = car.published
    assert topic == "/hive/guard/timed_cmd" or topic.endswith("timed")
    assert cmd["v"] == -0.15 and cmd["w"] == 0.0 and cmd["duration_s"] == pytest.approx(2.0)
    navs = [m for m in car.missions if m["capability"] == "nav_goal"]
    assert len(navs) == 2 and _goal_of(navs[0]["inputs"]) == pytest.approx(_goal_of(navs[1]["inputs"]))
    back = next(p for p in r.plans if p["steps"][0]["primitive"] == "timed_move")
    assert plan_steps(back)[-2:] == [("path", "path_check"), ("go", "nav_goal")] and back["planner"] == "llm"
    assert r.out.result["failed_candidates"][0]["id"] == "c0_3"


def test_the_llm_stops_and_reports_after_a_failed_goal(root):
    transport, _ = llm_says(reply("c0_3", "closest"), reply(map_area.STOP, "the arena looks blocked"))
    car = MapWorld(maps=("m0",), navs=[BLOCKED])
    r = run(env_of(root, config=CFG, transport=transport), car)
    assert r.out.status == "failed" and r.out.error["code"] == "COVERAGE_INCOMPLETE"
    assert "stop_and_report" in r.out.error["message"] and car.capabilities().count("nav_goal") == 1


def test_the_recovery_budget_is_two(root):
    car = MapWorld(maps=("m0",), navs=[BLOCKED] * 5)
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "COVERAGE_INCOMPLETE", r.out
    assert len(kinds(r, "options")) == 2 and car.capabilities().count("nav_goal") == 3
    assert r.out.result["goals_sent"] == 3 and len(r.out.result["failed_candidates"]) == 3
    assert "recovery budget" in r.out.error["message"]


def test_a_canceled_nav_goal_ends_the_attempt_without_recovery(root):
    car = MapWorld(maps=("m0",), navs=[nav_answer(status="cancelled", success=False, goal_status=5)])
    r = run(env_of(root), car)
    assert r.out.error["code"] == "nav_canceled" and kinds(r, "options") == []


# ------------------------------------------------------------------ the end: partial coverage is never success


def test_a_map_that_stays_below_the_target_is_coverage_incomplete_with_the_partial_map(root):
    car = MapWorld(maps=("m0",))
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "COVERAGE_INCOMPLETE", r.out
    res = r.out.result
    assert set(res) == {"area_id", "coverage", "map_ref", "unknown_regions", "goals_sent", "failed_candidates"}
    assert res["coverage"] < 0.95 and res["map_ref"]["id"] == "map_final" and res["unknown_regions"]
    assert res["map_ref"]["path"].endswith("_maps/area/map_final.pgm")  # the partial map is the area's too
    assert "no valid candidates" in r.out.error["message"] and res["goals_sent"] >= 1
    assert r.out.observations == []


def test_the_time_budget_ends_the_loop_before_another_goal(root, monkeypatch):
    clock = iter([0.0] + [10_000.0] * 1000)
    monkeypatch.setattr(map_area, "_now", lambda: next(clock))
    car = MapWorld(maps=("m0",))  # the final save is still m0: below the target
    r = run(env_of(root), car)
    assert r.out.error["code"] == "COVERAGE_INCOMPLETE" and "time budget" in r.out.error["message"]
    assert "nav_goal" not in car.capabilities() and r.out.result["goals_sent"] == 0


# ------------------------------------------------------------------ the mapped area


def test_map_area_maps_the_arena_and_verifies_the_coverage_from_the_saved_map(root):
    env, car = env_of(root), MapWorld()
    r = run(env, car)
    assert r.out.status == "succeeded" and r.out.error is None, r.out
    res = r.out.result
    assert set(res) == {"area_id", "coverage", "map_ref", "unknown_regions", "goals_sent", "failed_candidates"}
    final = map_area.map_dir_of(env, "run-test", "1.t1.a1-test") / "map_final"
    assert res["coverage"] == round(gd.coverage(gd.load_map(final), ARENA), 4) and res["coverage"] >= 0.95
    # A9: map_ref names the area's map (area/map_final): exactly the cells the coverage counts, so the known
    # fraction of the whole file the Executive serves is the reported coverage; the saved map stays beside it
    area = final.parent / "area" / "map_final"
    assert res["map_ref"] == gd.map_ref(area, root) and res["map_ref"]["path"].startswith("runs/run-test/")
    crop = gd.load_map(area)
    assert np.array_equal(crop.data, gd.area_view(gd.load_map(final), ARENA)[0])
    assert round(float(np.count_nonzero(crop.data != gd.UNKNOWN)) / crop.data.size, 4) == res["coverage"]
    meta = final.parent / "map_final.yaml"  # the map's .yaml stays beside its .pgm, both under runs/
    assert meta.is_file() and "image: map_final.pgm" in meta.read_text(encoding="utf-8")
    area_meta = area.parent / "map_final.yaml"
    assert area_meta.is_file() and "image: map_final.pgm" in area_meta.read_text(encoding="utf-8")
    assert (root / res["map_ref"]["path"]).parent == area_meta.parent and res["map_ref"]["path"].endswith(".pgm")
    assert res["goals_sent"] == 1 and res["failed_candidates"] == [] and res["area_id"] == "arena"
    # A9: the Executive reads area_mapped from observations_json (A8 contract); result_json no longer carries it
    assert r.out.observations == [{"kind": "area_mapped", "entity_id": "map:arena", "area_id": "arena",
                                   "attrs": {"coverage": res["coverage"], "map_ref": res["map_ref"]}}]
    assert car.saved == [("map_0", "m0"), ("map_1", "m3"), ("map_final", "m3")]
    assert [round(c["coverage"], 3) for c in kinds(r, "coverage")] == [0.177, 0.981]
    assert all("elapsed_s" in c for c in kinds(r, "coverage")) and r.progress[-1] == 1.0
    assert [p["skill"] for p in r.plans] == ["map_area"] * 5
    assert all(p["commit_point"] == p["steps"][-1]["id"] for p in r.plans)
    assert r.locations == [None]


def test_the_rule_never_calls_partial_coverage_success(root):
    """The success branch itself: a final map below the target (m3 rewritten to m0 at the final save) fails."""
    car = MapWorld(maps=("m0", "m3", "m0"))
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "COVERAGE_INCOMPLETE"
    assert r.out.result["coverage"] < 0.95 and "observation" not in r.out.result and r.out.observations == []


# ------------------------------------------------------------------ cancel


def test_a_cancel_mid_goal_saves_the_partial_map_and_commits_no_effect(root):
    env, car = env_of(root), MapWorld(maps=("m0",), navs=["hang"])
    ctx, _, _, _ = context(car)

    async def main():
        task = asyncio.ensure_future(registry.table(env)["map_area"][1](ctx, PARAMS))
        while "nav_goal" not in car.capabilities():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ctx.on_interrupt is not None
        return await ctx.on_interrupt("cancel")

    extra = asyncio.run(asyncio.wait_for(main(), 20))
    partial = map_area.map_dir_of(env, "run-test", "1.t1.a1-test") / "map_partial"
    assert extra == {"map_ref": gd.map_ref(partial.parent / "area" / "map_partial", root),
                     "coverage": round(gd.coverage(gd.load_map(partial), ARENA), 4)}
    assert car.capabilities()[-1] == "save_map" and car.saved[-1] == ("map_partial", "m0")
    assert ctx.effect_possible is False
    canceled = oc.interrupted("cancel", effect_possible=ctx.effect_possible)
    assert canceled.status == "canceled" and canceled.result == {"effect_committed": False}
    plan = [line for line in log_of(env) if line["kind"] == "plan"][-1]["plan"]
    assert plan_steps(plan) == [("save", "save_map")] and plan["steps"][0]["args"] == {"name": "map_partial"}


def test_a_cancel_finalizer_that_cannot_save_raises_for_the_instance(root):
    env = env_of(root)
    car = MapWorld(maps=("m0",), navs=["hang"], saves=[SAVED, SAVED, nav_failed(1)])
    ctx, _, _, _ = context(car)

    async def main():
        task = asyncio.ensure_future(registry.table(env)["map_area"][1](ctx, PARAMS))
        while "nav_goal" not in car.capabilities():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        car.saves = [nav_failed(1)]
        with pytest.raises(base.StepFailure, match="MAP_NOT_SAVED"):
            await ctx.on_interrupt("cancel")

    asyncio.run(asyncio.wait_for(main(), 20))


# ------------------------------------------------------------------ B5: a reachable area (a radius box past the walls)

FIELD = gd.Area(-1.0, -1.0, 5.0, 4.0)   # a box 1 m past the arena's walls on every side, as a policy radius makes it
FIELD_ARENA = "      arena: {x_min: 0.0, y_min: 0.0, x_max: 4.0, y_max: 3.0}"


def field_root(root, reachable=True):
    flag = ", reachable: true" if reachable else ""
    write_arena(root, edited(FIELD_ARENA, FIELD_ARENA + "\n      field: {x_min: -1.0, y_min: -1.0, x_max: 5.0, "
                                                       f"y_max: 4.0{flag}}}"))
    return root


def test_a_reachable_area_counts_the_walled_floor_and_its_walls_only(root):
    env, car = env_of(field_root(root)), MapWorld()
    r = run(env, car, MappingProxyType({"area_id": "field"}))
    assert r.out.status == "succeeded", r.out
    res = r.out.result
    assert set(res) == {"area_id", "coverage", "map_ref", "unknown_regions", "goals_sent", "failed_candidates"}
    final = gd.load_map(map_area.map_dir_of(env, "run-test", "1.t1.a1-test") / "map_final")
    width = env.body.facts["body.width_m"].value
    mask = gd.reachable(final, FIELD, car.at[:2], width / 2)
    assert res["coverage"] == round(gd.coverage(final, FIELD, mask), 4) >= 0.95
    assert gd.coverage(final, FIELD) < 0.5                          # the box itself: never the target
    assert mask.sum() < 0.5 * mask.size                             # the unseen cells past the walls are not area
    crop = gd.load_map(root / res["map_ref"]["path"][:-len(".pgm")])
    assert (crop.data[~mask] == gd.OCCUPIED).all()                  # written as not floor
    assert r.out.observations[0]["attrs"]["coverage"] == res["coverage"]
    assert all(c["reachable_cells"] > 0 for c in kinds(r, "coverage"))


def test_a_reachable_area_never_calls_partial_coverage_success(root):
    car = MapWorld(maps=("m0",))
    r = run(env_of(field_root(root)), car, MappingProxyType({"area_id": "field"}))
    assert r.out.status == "failed" and r.out.error["code"] == "COVERAGE_INCOMPLETE", r.out
    assert r.out.result["coverage"] < 0.95 and r.out.observations == []


def test_the_same_box_without_reachable_stays_a_box(root):
    r = run(env_of(field_root(root, reachable=False)), MapWorld(), MappingProxyType({"area_id": "field"}))
    assert r.out.status == "failed" and r.out.error["code"] == "COVERAGE_INCOMPLETE"
    assert r.out.result["coverage"] < 0.5
    assert all("reachable_cells" not in c for c in kinds(r, "coverage"))
