"""navigate_to(location_id, route_id|null) through run_skill, with a fake car on the nav stack (localization_state,
robot_pose, AgenticROS nav missions), the real laptop lidar_01 body and a temp arena (the real perception section and
a taught place). Refusals first: prechecks, params, the plan-time localization check, NO_PATH, a missed arrival, a
lost epoch, a stale or foreign pose, a nav timeout and a cancel mid-route; then the arrival with fake_world's exact
result keys and the location belief it sets."""
import asyncio
import dataclasses
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError, MissionResult
from hive_agent.body import load_body
from hive_agent.core import outcome as oc
from hive_agent.core.health import HealthView, LocalizationState
from hive_agent.core.skills import SkillContext
from hive_agent.llm import client as llm
from hive_agent.skills import base, reading, registry
from hive_agent.skills import step_plan as sp
from hive_agent.teach import store
from teach_builders import place_entry

REPO = Path(__file__).resolve().parents[2]
LIDAR, CAMERA = "lidar_01", "camera_01"
PLACE = (2.0, 1.0, math.pi / 2)   # the taught dropoff_zone pose of lidar_01 (map frame)
START = (0.55, 1.5, 0.0)
EPOCH = 3
POSE_TOPIC, STATE_TOPIC = "/hive/robot_pose", "/hive/localization_state"
PARAMS = {"location_id": "dropoff_zone", "route_id": None}
STALE = AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once", "Timeout waiting for message on /hive/robot_pose")


def pose_msg(k, x, y, yaw, frame="map"):
    return {"header": {"stamp": {"sec": 3000 + k, "nanosec": 0}, "frame_id": frame},
            "pose": {"position": {"x": x, "y": y, "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


def state_msg(ok=True, epoch=EPOCH, age_s=0.05):
    return {"data": json.dumps({"ok": ok, "epoch": epoch, "age_s": age_s})}


def answer(capability, status="ok", step_status="ok", **outputs):
    out = {"success": True, "goal_status": 4, "error_code": 0, "error_msg": ""}
    if capability == "path_check":
        out["path"] = {"header": {"frame_id": "map"}, "poses": [base.map_pose(*START), base.map_pose(*PLACE)]}
    out.update(outputs)
    return MissionResult(status=status, summary="FAKE", steps=({"id": "x", "status": step_status, "outputs": out},),
                         raw={})


def _yaw_of(goal):
    q = goal["pose"]["pose"]["orientation"]
    return math.atan2(2 * q["w"] * q["z"], 1 - 2 * q["z"] * q["z"])


class NavigateCar:
    """A car on the nav stack. robot_pose: a new stamp on every read, at the car's position. localization_state:
    `states` in read order (the last one stays; a plan reads it at fresh_loc, loc and loc_after). Missions: answers
    from `paths` / `navs` (default: a path, an arrival); "hang" blocks until cancelled. A nav_goal that succeeds
    moves the car to the goal plus the next `miss` offset (dx, dy, dyaw)."""

    def __init__(self, states=None, paths=None, navs=None, miss=None, frame="map", pose_error=None, broken=False):
        self.states = list(states or [state_msg()])
        self.paths, self.navs, self.miss = list(paths or []), list(navs or []), list(miss or [])
        self.at, self.frame, self.pose_error, self.broken, self.k = START, frame, pose_error, broken, 0
        self.reads, self.missions = [], []

    async def read(self, topic, mtype, timeout_ms):
        self.reads.append(topic)
        if topic == STATE_TOPIC:
            msg = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        elif topic == POSE_TOPIC:
            if self.pose_error is not None and self.missions:
                raise self.pose_error
            self.k += 1
            msg = pose_msg(self.k, *self.at, frame=self.frame)
            if self.broken and self.missions:
                del msg["pose"]["orientation"]
        else:
            raise AssertionError(f"navigate_to read {topic}")
        return SimpleNamespace(message=msg, truncated=False)

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        (step,) = steps
        cap, goal = step["capability"], step["inputs"]["goal"]
        self.missions.append({"capability": cap, "goal": goal, "name": name, "timeout_s": timeout_s,
                              "mission_id": mission_id})
        queue = self.paths if cap == "path_check" else self.navs
        reply = queue.pop(0) if queue else answer(cap)
        if reply == "hang":
            await asyncio.sleep(3600)
        if isinstance(reply, BaseException):
            raise reply
        outputs = reply.steps[0]["outputs"]
        if cap == "nav_goal" and reply.status == "ok" and outputs.get("goal_status") == 4:
            p = goal["pose"]["pose"]["position"]
            dx, dy, dyaw = self.miss.pop(0) if self.miss else (0.0, 0.0, 0.0)
            self.at = (p["x"] + dx, p["y"] + dy, math.remainder(_yaw_of(goal) + dyaw, 2 * math.pi))
        return mission_id, dataclasses.replace(reply, steps=tuple({**s, "id": step["id"]} for s in reply.steps))

    def capabilities(self):
        return [m["capability"] for m in self.missions]


def _arena_text():
    return (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    (r / "arena" / "arena.laptop.yaml").write_text(_arena_text().rstrip("\n") + "\n", encoding="utf-8")
    store.write_entry(r, "laptop", "places", "dropoff_zone", LIDAR, place_entry(pose=PLACE, epoch=EPOCH))
    return r


def env_of(root, robot=LIDAR, config=None, transport=None):
    body = load_body(REPO / "robots", robot, "laptop")
    return base.SkillEnv(robot_id=robot, body=body, profile="laptop", root=root, llm_config=config,
                         llm_transport=transport)


def context(car, carried=None, attempt="1.t1.a1-test"):
    plans, locations = [], []
    ctx = SkillContext(lambda fraction: None, car, attempt_id=attempt, run_id="run-test", publish_plan=plans.append,
                       health=lambda: {"problems": []},
                       beliefs=lambda: {"carried_object": carried, "location_id": "parked"},
                       set_location=locations.append)
    return ctx, plans, locations


def run(env, car, params=PARAMS, carried=None, attempt="1.t1.a1-test"):
    ctx, plans, locations = context(car, carried, attempt)
    out = asyncio.run(registry.table(env)["navigate_to"][1](ctx, params))
    log = [json.loads(line) for line in
           (env.runs_dir / "run-test" / f"{attempt}.jsonl").read_text(encoding="utf-8").splitlines()]
    return SimpleNamespace(out=out, plans=plans, locations=locations, log=log, ctx=ctx)


def health(localization=LocalizationState(True, EPOCH, 0.05), error=""):
    return HealthView((), "idle", frozenset({"lidar"}), localization, error)


def precheck(root, params=PARAMS, view=None):
    return registry.table(env_of(root))["navigate_to"][2](params, view or health())


def reply(option, rationale="the pose may lag the arrival"):
    return {"model": "test-model", "choices": [{"message": {"content": json.dumps(
        {"option_id": option, "rationale": rationale})}}], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}


CFG = llm.LlmConfig("http://127.0.0.1:9/v1", "test-model", "sk-test-key")


# ------------------------------------------------------------------ params, table, prechecks (refusals first)


@pytest.mark.parametrize("params", [
    {}, {"location_id": "dropoff_zone"}, {"route_id": None}, {**PARAMS, "speed": 1},
    {"location_id": "Dropoff", "route_id": None}, {"location_id": 3, "route_id": None},
    {"location_id": "dropoff_zone", "route_id": 3}, {"location_id": "dropoff_zone", "route_id": "Pickup Corridor"},
])
def test_params_are_exact(params):
    assert registry.SKILLS["navigate_to"].params_problem(params)


def test_good_params_pass():
    skill = registry.SKILLS["navigate_to"]
    assert skill.params_problem(PARAMS) is None
    assert skill.params_problem({"location_id": "dropoff_zone", "route_id": "pickup_corridor"}) is None


def test_only_a_body_that_declares_navigate_to_serves_it(root):
    assert "navigate_to" in registry.table(env_of(root, LIDAR))
    assert "navigate_to" not in registry.table(env_of(root, CAMERA))


@pytest.mark.parametrize("params, view, code, words", [
    ({"location_id": "pickup_zone", "route_id": None}, health(), "PLACE_NOT_TAUGHT",
     "hive-agent teach place lidar_01 pickup_zone"),
    (PARAMS, health(None, "localization_state: no message within 1000 ms"), "LOCALIZATION_INVALID", "no message"),
    (PARAMS, health(LocalizationState(False, EPOCH, None)), "LOCALIZATION_INVALID", "not ok"),
    (PARAMS, health(LocalizationState(True, 4, 0.05)), "LOCALIZATION_INVALID", "epoch 4"),
])
def test_precheck_rejects(root, params, view, code, words):
    got, message = precheck(root, params, view)
    assert got == code and words in message


def test_precheck_without_a_map_pose_is_not_ready(root):
    code, message = registry.SKILLS["navigate_to"].precheck(env_of(root, CAMERA), PARAMS, health())
    assert code == "not_ready" and "map pose" in message


def test_precheck_without_perception_navigate_to_is_not_ready(root):
    path = root / "arena" / "arena.laptop.yaml"
    text = path.read_text(encoding="utf-8")
    kept = "\n".join(line for line in text.splitlines() if not line.startswith("  navigate_to:")) + "\n"
    assert kept != text
    path.write_text(kept, encoding="utf-8")
    code, message = precheck(root)
    assert code == "not_ready" and "perception.navigate_to" in message


def test_a_place_taught_on_another_pose_topic_is_not_taught(root):
    store.write_entry(root, "laptop", "places", "dropoff_zone", LIDAR, place_entry(topic="/other/pose"))
    code, message = precheck(root)
    assert code == "PLACE_NOT_TAUGHT" and "/other/pose" in message


def test_precheck_passes_when_taught_and_localized_in_the_places_epoch(root):
    assert precheck(root) is None


# ------------------------------------------------------------------ failures of a run


def test_a_place_gone_at_run_time_fails_without_a_mission(root):
    path = root / "arena" / "arena.laptop.yaml"
    path.write_text(_arena_text().rstrip("\n") + "\n", encoding="utf-8")
    car = NavigateCar()
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "PLACE_NOT_TAUGHT"
    assert car.missions == [] and r.locations == []


@pytest.mark.parametrize("state, words", [
    (state_msg(ok=False), "not ok"),
    (state_msg(epoch=4), "epoch 4"),                     # SLAM reset since acceptance: another map
    ({"data": "{}"}, "localization_state"),              # malformed: never ok
])
def test_localization_lost_before_the_goal_sends_no_mission(root, state, words):
    car = NavigateCar(states=[state])
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID"
    assert words in r.out.error["message"]
    assert car.missions == [] and r.locations == []


def test_no_path_sends_no_nav_goal(root):
    car = NavigateCar(paths=[answer("path_check", "failed", "failed", success=False, goal_status=6, error_code=208)])
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "NO_PATH"
    assert car.capabilities() == ["path_check"] and r.locations == []


def test_a_nav_timeout_is_command_expired_and_the_location_unknown(root):
    expired = AgenticRosError(COMMAND_EXPIRED, "run_mission", "mission hive_x timed out after 60 s")
    car = NavigateCar(navs=[expired])
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "COMMAND_EXPIRED"
    assert car.capabilities() == ["path_check", "nav_goal"] and r.locations == [None]


def test_a_blocked_route_is_not_retried(root):
    car = NavigateCar(navs=[answer("nav_goal", "failed", "failed", success=False, goal_status=6, error_code=105)])
    r = run(env_of(root), car)
    assert r.out.error["code"] == "route_blocked" and car.capabilities() == ["path_check", "nav_goal"]
    assert r.locations == [None]


@pytest.mark.parametrize("miss, words", [
    ((0.25, 0.0, 0.0), "0.250 m"),
    ((0.0, 0.0, 0.35), "0.350 rad"),
])
def test_a_missed_arrival_without_llm_reports_not_arrived(root, miss, words):
    car = NavigateCar(miss=[miss])
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "NOT_ARRIVED" and words in r.out.error["message"]
    assert r.out.result["recovery"] == {"failure": "NOT_ARRIVED", "options": ["reissue_nav_goal", "report_failed"],
                                        "chosen": "report_failed", "source": "fallback"}
    assert car.capabilities() == ["path_check", "nav_goal"]   # the fallback never moves the car again
    assert r.locations == [None]
    arrival = next(line for line in r.log if line["kind"] == "arrival")
    assert arrival["xy_error_m"] == pytest.approx(math.hypot(*miss[:2]), abs=1e-3)


def test_a_missed_arrival_the_llm_reissues_arrives(root):
    env = env_of(root, config=CFG, transport=lambda *a: reply("reissue_nav_goal"))
    car = NavigateCar(miss=[(0.25, 0.0, 0.0), (0.05, 0.0, 0.0)])
    r = run(env, car)
    assert r.out.status == "succeeded" and r.out.result == {"location_id": "dropoff_zone", "carried_object": None}
    assert car.capabilities() == ["path_check", "nav_goal", "path_check", "nav_goal"]
    assert [p["planner"] for p in r.plans] == ["template", "llm"]
    assert r.locations == [None, None, "dropoff_zone"]


def test_a_new_epoch_after_the_goal_is_not_an_arrival(root):
    car = NavigateCar(states=[state_msg(), state_msg(), state_msg(epoch=4)])
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID"
    assert r.locations == [None]


def test_a_pose_of_another_frame_is_not_an_arrival(root):
    r = run(env_of(root), NavigateCar(frame="odom"))
    assert r.out.error["code"] == "LOCALIZATION_INVALID" and "frame odom" in r.out.error["message"]
    assert r.locations == [None]


@pytest.mark.parametrize("car", [lambda: NavigateCar(broken=True), lambda: NavigateCar(pose_error=STALE)])
def test_a_stale_or_broken_pose_after_the_goal_is_reported_by_the_fallback(root, car):
    car = car()
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "SENSOR_STALE"
    assert r.out.result["recovery"]["chosen"] == "report_failed" and r.out.result["recovery"]["source"] == "fallback"
    assert car.capabilities() == ["path_check", "nav_goal"] and r.locations == [None]


def test_a_cancel_mid_route_propagates_and_commits_no_effect(root):
    env, car = env_of(root), NavigateCar(navs=["hang"])
    ctx, _, locations = context(car)

    async def main():
        task = asyncio.ensure_future(registry.table(env)["navigate_to"][1](ctx, PARAMS))
        while "nav_goal" not in car.capabilities():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(main(), 10))
    assert locations == [None] and ctx.effect_possible is False
    canceled = oc.interrupted("cancel", effect_possible=ctx.effect_possible)
    assert canceled.status == "canceled" and canceled.result == {"effect_committed": False}
    log = [json.loads(line) for line in
           (env.runs_dir / "run-test" / "1.t1.a1-test.jsonl").read_text(encoding="utf-8").splitlines()]
    nav = [line for line in log if line["kind"] == "mcp" and line["tool"] == "run_mission"][-1]
    assert nav["ok"] is False and nav["error"].startswith("CancelledError")


# ------------------------------------------------------------------ the arrival


def test_navigate_to_arrives_at_the_taught_place(root):
    env, car = env_of(root), NavigateCar()
    r = run(env, car)
    assert r.out.status == "succeeded" and r.out.error is None and r.out.observations == []
    assert r.out.result == {"location_id": "dropoff_zone", "carried_object": None}
    assert r.locations == [None, "dropoff_zone"] and r.ctx.effect_possible is False
    (published,) = r.plans
    plan = sp.StepPlan.model_validate(published)
    assert [s.primitive for s in plan.steps] == ["check_fresh", "read", "classify", "path_check", "nav_goal",
                                                 "check_fresh", "read", "read", "classify", "report"]
    assert sp.plan_problems(plan, env.body) == [] and plan.commit_point == "report"
    steps = {s.id: s.args for s in plan.steps}
    assert steps["nav"] == {"x": 2.0, "y": 1.0, "yaw": pytest.approx(math.pi / 2), "timeout_ms": 60000}
    assert steps["path"]["timeout_ms"] == 10000
    assert car.capabilities() == ["path_check", "nav_goal"]
    nav = car.missions[1]
    assert nav["timeout_s"] == 60 and nav["goal"]["pose"]["header"]["frame_id"] == "map"
    assert nav["goal"]["pose"]["pose"]["position"]["x"] == 2.0
    arrival = next(line for line in r.log if line["kind"] == "arrival")
    assert arrival["xy_error_m"] == pytest.approx(0.0, abs=1e-6) and arrival["route_id"] is None
    assert arrival["epoch"] == EPOCH and arrival["path_length_m"] == pytest.approx(1.534, abs=1e-3)


def test_the_arrival_carries_the_believed_object_and_logs_the_route(root):
    car = NavigateCar(miss=[(0.15, 0.0, 0.25)])   # inside 0.2 m / 0.3 rad
    r = run(env_of(root), car, {"location_id": "dropoff_zone", "route_id": "pickup_corridor"}, carried="red_block_1")
    assert r.out.result == {"location_id": "dropoff_zone", "carried_object": "red_block_1"}
    arrival = next(line for line in r.log if line["kind"] == "arrival")
    assert arrival["route_id"] == "pickup_corridor" and arrival["yaw_error_rad"] == pytest.approx(0.25, abs=1e-3)


# ------------------------------------------------------------------ the shared map pose parser


@pytest.mark.parametrize("message, error", [
    (pose_msg(1, 0.0, 0.0, 0.0, frame="odom"), reading.NotInMap),
    ({"header": {"frame_id": "map"}}, ValueError),
    (pose_msg(1, float("nan"), 0.0, 0.0), ValueError),
    (pose_msg(1, True, 0.0, 0.0), ValueError),
    ("pose", ValueError),
])
def test_a_bad_map_pose_raises(message, error):
    with pytest.raises(error):
        reading.map_pose_of(message)


def test_a_map_pose_parses():
    x, y, yaw = reading.map_pose_of(pose_msg(1, 1.5, -2.0, -2.5))
    assert (x, y) == (1.5, -2.0) and yaw == pytest.approx(-2.5)
