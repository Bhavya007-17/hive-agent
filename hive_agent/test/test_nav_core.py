"""The core pieces navigate_to stands on (A6), refusals first: the pose sensors a slam body gets from the agent
machine's nav stack, the step-plan rules of nav_goal / path_check, the localization state in the cached health, and
run_primitive sending nav_goal / path_check as one named AgenticROS mission each, with Nav2's answers mapped to
failure codes (never to success)."""
import asyncio
import dataclasses
import json
import math
from pathlib import Path

import pytest

from agent_stubs import FakeClient, StubBody
from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError, MissionResult
from hive_agent.body import load_body, schema
from hive_agent.core import health as hl
from hive_agent.skills import base
from hive_agent.skills import step_plan as sp

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def lidar():
    return load_body(REPO / "robots", "lidar_01", "laptop")


@pytest.fixture(scope="module")
def camera():
    return load_body(REPO / "robots", "camera_01", "laptop")


# ------------------------------------------------------------------ pose sensors


def test_a_body_without_localization_has_no_pose_sensors(camera):
    assert camera.localization == "none"
    assert camera.pose_sensors() == ()


def test_a_slam_body_has_the_nav_stacks_pose_sensors(lidar):
    assert lidar.localization == "slam"
    assert {s[0]: s[1:] for s in lidar.pose_sensors()} == {
        "robot_pose": ("pose", "/hive/robot_pose", "geometry_msgs/msg/PoseStamped", 5.0),
        "localization": ("localization", "/hive/localization_state", "std_msgs/msg/String", 5.0),
    }


def test_pose_sensor_ids_never_collide_with_body_sensor_ids(lidar):
    body_ids = {s["id"] for s in lidar.summary()["sensors"]}
    assert body_ids and not body_ids & {s[0] for method in schema.POSE_SENSORS.values() for s in method}


def test_skill_env_finds_a_pose_sensor_by_kind(lidar, camera, tmp_path):
    env = base.SkillEnv(robot_id="lidar_01", body=lidar, profile="laptop", root=tmp_path)
    assert env.sensor("pose") == ("robot_pose", "/hive/robot_pose", "geometry_msgs/msg/PoseStamped", 5.0)
    assert env.sensor("localization")[0] == "localization"
    assert env.sensor("lidar")[0] == "lidar"
    assert base.SkillEnv(robot_id="camera_01", body=camera, profile="laptop", root=tmp_path).sensor("pose") is None


# ------------------------------------------------------------------ step-plan rules


def plan(body, steps):
    return sp.StepPlan.model_validate({
        "schema": sp.SCHEMA, "attempt_id": "1.t1.a1-abcd", "robot_id": body.robot_id, "skill": "navigate_to",
        "body_digest": body.digest, "steps": steps, "commit_point": "report", "planner": "template",
        "rationale": "test"})


FRESH_LOC = {"id": "fresh_loc", "primitive": "check_fresh", "args": {"sensor": "localization", "timeout_ms": 600}}
GOAL = {"x": 2.0, "y": 1.5, "yaw": 0.0, "timeout_ms": 60000}


def nav_steps(**changes):
    nav = {"id": "nav", "primitive": "nav_goal", "args": {**GOAL, **changes}}
    return [FRESH_LOC, {"id": "path", "primitive": "path_check", "args": dict(GOAL, timeout_ms=10000)}, nav,
            {"id": "report", "primitive": "report", "args": {}}]


def test_a_nav_plan_of_a_slam_body_passes(lidar):
    steps = nav_steps()
    steps.insert(1, {"id": "pose", "primitive": "read", "args": {"sensor": "localization", "timeout_ms": 600}})
    assert sp.plan_problems(plan(lidar, steps), lidar) == []


@pytest.mark.parametrize("change, expect", [
    ({"x": "2"}, "x '2' must be a finite number"),
    ({"y": math.nan}, "y nan must be a finite number"),
    ({"x": True}, "x True must be a finite number"),
    ({"yaw": 3.3}, "yaw 3.3 must be in [-pi, pi]"),
    ({"timeout_ms": 0}, "timeout_ms 0 must be an integer in (0, 120000]"),
    ({"timeout_ms": 120001}, "timeout_ms 120001 must be an integer in (0, 120000]"),
    ({"timeout_ms": 1.5}, "timeout_ms 1.5 must be an integer"),
    ({"frame_id": "odom"}, "unknown arg frame_id"),
])
def test_bad_nav_args_are_refused(lidar, change, expect):
    problems = sp.plan_problems(plan(lidar, nav_steps(**change)), lidar)
    assert any(expect in p for p in problems), problems


def test_a_missing_nav_arg_is_refused(lidar):
    steps = nav_steps()
    steps[2] = {"id": "nav", "primitive": "nav_goal", "args": {"x": 1.0, "y": 1.0, "timeout_ms": 1000}}
    assert "step nav (nav_goal): missing arg yaw" in sp.plan_problems(plan(lidar, steps), lidar)


def test_navigating_before_a_check_fresh_of_localization_is_refused(lidar):
    problems = sp.plan_problems(plan(lidar, nav_steps()[1:]), lidar)
    assert "step path (path_check): navigates before a check_fresh of localization" in problems
    assert "step nav (nav_goal): navigates before a check_fresh of localization" in problems


def test_a_pose_sensor_of_a_body_without_localization_is_refused(camera):
    steps = [{"id": "fresh", "primitive": "check_fresh", "args": {"sensor": "robot_pose", "timeout_ms": 600}},
             {"id": "report", "primitive": "report", "args": {}}]
    problems = sp.plan_problems(plan(camera, steps), camera)
    assert any("sensor robot_pose is not a body sensor" in p for p in problems), problems


def test_nav_goal_on_a_body_without_it_is_refused(camera):
    problems = sp.plan_problems(plan(camera, nav_steps()), camera)
    assert any("primitive nav_goal is not in the body" in p for p in problems), problems


# ------------------------------------------------------------------ localization in the cached health


def state(ok=True, epoch=3, age_s=0.05):
    return json.dumps({"ok": ok, "epoch": epoch, "age_s": age_s})


@pytest.mark.parametrize("text", [
    "not json", json.dumps([1]), json.dumps({"ok": True, "epoch": 3}),
    json.dumps({"ok": True, "epoch": 3, "age_s": 0.1, "map": "x"}), state(ok="yes"), state(epoch=-1),
    state(epoch=2.0), state(epoch=True), state(age_s="0.1"), state(age_s=math.inf),
])
def test_a_malformed_localization_state_raises(text):
    with pytest.raises(ValueError):
        hl.localization_of({"data": text})


def test_a_localization_state_parses():
    assert hl.localization_of({"data": state()}) == hl.LocalizationState(True, 3, 0.05)
    assert hl.localization_of({"data": state(ok=False, age_s=None)}) == hl.LocalizationState(False, 3, None)


class LocClient(FakeClient):
    def __init__(self, text):
        super().__init__()
        self.text = text

    async def read(self, topic, mtype, timeout_ms):
        if topic == "/hive/localization_state":
            self.calls.append(("read", topic))
            if self.text is None:
                raise TimeoutError("no message on /hive/localization_state")
            return type("R", (), {"message": {"data": self.text}, "truncated": False})()
        return await super().read(topic, mtype, timeout_ms)


LOC = ("/hive/localization_state", "std_msgs/msg/String")


def poll(client, localization=LOC):
    return asyncio.run(hl.poll_once(client, (), guarded=True, localization=localization, clock=lambda: 100.0))


def test_a_body_without_localization_reads_no_localization_state():
    client = LocClient(state())
    snap = poll(client, localization=None)
    assert snap.localization is None and ("read", LOC[0]) not in client.calls
    view = hl.evaluate(snap, 101.0)
    assert view.localization is None and view.localization_error == "the body has no localization"


def test_the_health_carries_a_fresh_localization_state():
    snap = poll(LocClient(state()))
    view = hl.evaluate(snap, 101.0)
    assert view.localization == hl.LocalizationState(True, 3, 0.05) and view.ok
    assert snap.as_dict(101.0)["localization"] == {"ok": True, "state": {"ok": True, "epoch": 3, "age_s": 0.05},
                                                   "error": ""}


def test_lost_localization_is_reported_but_never_makes_the_car_unhealthy():
    view = hl.evaluate(poll(LocClient(state(ok=False, age_s=None))), 101.0)
    assert view.ok and view.localization == hl.LocalizationState(False, 3, None)
    view = hl.evaluate(poll(LocClient(None)), 101.0)
    assert view.ok and view.localization is None and "no message" in view.localization_error
    view = hl.evaluate(poll(LocClient("garbage")), 101.0)
    assert view.localization is None and "localization_state" in view.localization_error


def test_a_stale_snapshot_or_a_dead_server_has_no_localization():
    snap = poll(LocClient(state()))
    stale = hl.evaluate(snap, 100.0 + hl.MAX_AGE_S + 1)
    assert stale.localization is None and "stale" in stale.localization_error
    dead = asyncio.run(hl.poll_once(None, (), guarded=True, localization=LOC, clock=lambda: 100.0))
    assert hl.evaluate(dead, 101.0).localization is None


# ------------------------------------------------------------------ run_primitive nav_goal / path_check


def mission_result(status="ok", step_status="ok", outputs=None):
    outputs = {"success": True, "goal_status": 4, "error_code": 0, "error_msg": ""} if outputs is None else outputs
    step = {"id": "nav", "capability": "nav_goal", "status": step_status, "outputs": outputs}
    return MissionResult(status=status, summary="FAKE", steps=(step,), raw={})


class NavCar:
    def __init__(self, *answers):
        self.answers, self.missions = list(answers), []

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        self.missions.append({"steps": steps, "name": name, "timeout_s": timeout_s, "mission_id": mission_id})
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        sent = steps[0]["id"]  # Synapse answers each step under the id it was sent with
        return mission_id, dataclasses.replace(answer, steps=tuple({**s, "id": sent} for s in answer.steps))


def nav_run(lidar, tmp_path, car):
    env = base.SkillEnv(robot_id="lidar_01", body=lidar, profile="laptop", root=tmp_path)
    log = base.AttemptLog(tmp_path / "attempt.jsonl")
    return base.Run(env, {}, "1.t1.a1-test", "run-test", None, log, base.RecordingClient(car, log))


def step(primitive="nav_goal", **args):
    return sp.Step(id="nav" if primitive == "nav_goal" else "path", primitive=primitive, args={**GOAL, **args})


def test_nav_goal_sends_one_named_mission_with_the_map_pose(lidar, tmp_path):
    car = NavCar(mission_result())
    out = asyncio.run(base.run_primitive(nav_run(lidar, tmp_path, car), step(yaw=math.pi / 2)))
    assert out["goal_status"] == 4
    (sent,) = car.missions
    assert sent["timeout_s"] == 60.0 and sent["mission_id"].startswith("hive_") and sent["mission_id"].endswith("_nav")
    (mission_step,) = sent["steps"]
    assert mission_step["capability"] == "nav_goal" and set(mission_step["inputs"]) == {"goal"}
    pose = mission_step["inputs"]["goal"]["pose"]
    assert pose["header"] == {"frame_id": "map"}
    assert pose["pose"]["position"] == {"x": 2.0, "y": 1.5, "z": 0.0}
    q = pose["pose"]["orientation"]
    assert (q["x"], q["y"]) == (0.0, 0.0) and math.isclose(q["z"], math.sqrt(0.5)) and math.isclose(q["w"], q["z"])
    logged = [json.loads(line) for line in (tmp_path / "attempt.jsonl").read_text().splitlines()]
    assert [(e["tool"], e["ok"], e["args"]["mission_id"]) for e in logged] == [("run_mission", True,
                                                                                 sent["mission_id"])]


def test_every_nav_mission_has_its_own_id(lidar, tmp_path):
    car = NavCar(mission_result(), mission_result())
    run = nav_run(lidar, tmp_path, car)
    asyncio.run(base.run_primitive(run, step()))
    asyncio.run(base.run_primitive(run, step()))
    assert car.missions[0]["mission_id"] != car.missions[1]["mission_id"]


def test_path_check_asks_the_planner_from_the_robots_pose(lidar, tmp_path):
    path = {"poses": [{"pose": {"position": {"x": 0.0, "y": 0.0}}}, {"pose": {"position": {"x": 3.0, "y": 4.0}}}]}
    car = NavCar(mission_result(outputs={"success": True, "goal_status": 4, "error_code": 0, "path": path}))
    out = asyncio.run(base.run_primitive(nav_run(lidar, tmp_path, car), step("path_check", timeout_ms=10000)))
    assert out == {"poses": 2, "length_m": 5.0}
    goal = car.missions[0]["steps"][0]["inputs"]["goal"]
    assert car.missions[0]["steps"][0]["capability"] == "path_check"
    assert goal["use_start"] is False and goal["planner_id"] == "" and goal["goal"]["header"] == {"frame_id": "map"}


@pytest.mark.parametrize("primitive, answer, code", [
    ("path_check", mission_result(outputs={"success": True, "goal_status": 4, "error_code": 0, "path": {"poses": []}}),
     "NO_PATH"),
    ("path_check", mission_result(outputs={"success": True, "goal_status": 4, "error_code": 0}), "NO_PATH"),
    ("path_check", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 208}),
     "NO_PATH"),
    ("path_check", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 206}),
     "NO_PATH"),
    ("path_check", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 203}),
     "LOCALIZATION_INVALID"),
    ("nav_goal", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 202}),
     "LOCALIZATION_INVALID"),
    ("nav_goal", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 102}),
     "LOCALIZATION_INVALID"),
    ("nav_goal", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 208}),
     "NO_PATH"),
    ("nav_goal", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 105}),
     "route_blocked"),
    ("nav_goal", mission_result("error", "error", {"success": False, "goal_status": 6, "error_code": 0}),
     "nav_failed"),
    ("nav_goal", mission_result("error", "error", {"success": False, "goal_status": 5, "error_code": 0}),
     "nav_canceled"),
    ("nav_goal", mission_result("cancelled", "cancelled", {}), "nav_canceled"),
    ("nav_goal", mission_result(outputs={"success": True, "goal_status": None}), "nav_failed"),
    ("nav_goal", mission_result(outputs={"success": False, "goal_status": 4}), "nav_failed"),
    ("nav_goal", MissionResult("error", "FAKE", ({"id": "nav", "status": "error",
                                                  "error": "Blocked: position outside workspaceLimits"},), {}),
     "unreachable"),
    ("nav_goal", MissionResult("error", "FAKE", (), {}), "nav_failed"),
    ("nav_goal", AgenticRosError(COMMAND_EXPIRED, "run_mission", "timed out waiting for the mission"),
     COMMAND_EXPIRED),
])
def test_nav_answers_that_are_not_an_arrival_fail_with_a_code(lidar, tmp_path, primitive, answer, code):
    car = NavCar(answer)
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(nav_run(lidar, tmp_path, car), step(primitive)))
    assert err.value.code == code and err.value.step == ("nav" if primitive == "nav_goal" else "path")


def test_a_cancelled_nav_primitive_propagates_the_cancel(lidar, tmp_path):
    car = NavCar(asyncio.CancelledError())
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(base.run_primitive(nav_run(lidar, tmp_path, car), step()))


def test_a_nav_primitive_without_a_car_is_service_unavailable(lidar, tmp_path):
    run = nav_run(lidar, tmp_path, None)
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(run, step()))
    assert err.value.code == "SERVICE_UNAVAILABLE"


def test_stub_bodies_keep_the_loaded_body_contract():
    assert StubBody("rover_x").pose_sensors() == ()
    assert StubBody("rover_x", localization="slam").pose_sensors() == schema.POSE_SENSORS["slam"]


# ------------------------------------------------------------------ instance wiring


def test_the_instance_polls_the_localization_state_of_a_slam_body_only(lidar, camera):
    from hive_agent.core import instance
    assert instance.localization_topic(lidar) == LOC
    assert instance.localization_topic(camera) is None


def test_the_location_belief_is_a_location_id_or_unknown():
    from hive_agent.core.runstate import RunState
    state = RunState(location_id="dock")
    before = state.beliefs()
    state.set_location(None)
    assert state.beliefs() == {"carried_object": None, "location_id": None} and before["location_id"] == "dock"
    state.set_location("bay_1")
    assert state.beliefs()["location_id"] == "bay_1"
    for bad in ("", 3, True):
        with pytest.raises(ValueError):
            state.set_location(bad)
    assert state.beliefs()["location_id"] == "bay_1"


def test_a_skill_context_without_an_instance_believes_nothing():
    from hive_agent.core.skills import SkillContext
    ctx = SkillContext(progress=lambda f: None)
    assert ctx.beliefs() == {"carried_object": None, "location_id": None}
    assert ctx.set_location("bay_1") is None
