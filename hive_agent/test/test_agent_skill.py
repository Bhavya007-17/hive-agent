"""B4: find_object / pursue_goal are served by capability (camera + depth + drive + behaviour), never by robot id;
the client may call the perception services; params, the verifier's freshness rules, the odometry pose on the floor
and the tool list follow the body."""
import asyncio
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hive_agent.agent import runtime as agent_runtime
from hive_agent.agent import tools
from hive_agent.body.loader import load_body
from hive_agent.core.instance import service_allowlist
from hive_agent.core.skills import Catalog
from hive_agent.skills import base, find_object, registry

from agent_fakes import ROOT, Sim, SimRuntime, limits

BOUNDS = (-0.5, -0.5, 3.5, 2.5)


@pytest.fixture(scope="module")
def bodies():
    return {rid: load_body(ROOT / "robots", rid, "laptop") for rid in ("camera_01", "lidar_01", "gripper_01")}


def test_the_agent_skills_follow_capabilities_not_the_skills_list(bodies):
    cam, lidar, grip = bodies["camera_01"], bodies["lidar_01"], bodies["gripper_01"]
    assert "find_object" not in cam.skills                     # no body file changes (the calibration digest stays)
    assert registry.capability_skills(cam) == ("find_object", "pursue_goal")
    assert registry.capability_skills(lidar) == () and registry.capability_skills(grip) == ()
    assert set(registry.served_names(cam)) >= {"find_object", "pursue_goal", "search_object"}
    env = base.SkillEnv(robot_id="camera_01", body=cam, profile="laptop", root=ROOT)
    assert {"find_object", "pursue_goal"} <= set(registry.table(env))
    assert "find_object" not in registry.table(base.SkillEnv(robot_id="lidar_01", body=lidar, profile="laptop",
                                                             root=ROOT))


def test_the_catalog_accepts_capability_skills_with_no_unknown_evidence(bodies):
    cam = bodies["camera_01"]
    cat = Catalog(cam, conformance=False, implemented={"find_object": find_object.find_params_problem},
                  by_capability=("find_object",))
    assert cat.has("find_object") and cat.implemented("find_object") and cat.unknown_evidence("find_object") == ()
    assert "find_object" in cat.skills() and not Catalog(cam, conformance=False).has("find_object")


def test_the_client_may_call_the_perception_services_only_on_a_behaviour_body(bodies):
    allow = service_allowlist(bodies["camera_01"])
    assert allow[agent_runtime.DETECT] == allow[agent_runtime.TRACK] == "hive_interfaces/srv/FleetControl"
    assert "/hive/behavior/start" in allow
    assert service_allowlist(bodies["lidar_01"]) == {}


def test_the_tools_come_from_capabilities(bodies):
    caps = tools.capabilities(bodies["camera_01"])
    names = tools.names(tools.build(caps, bodies["camera_01"].primitives, limits()))
    assert list(names) == ["look", "scan", "turn", "drive", "explore", "approach", "stop", "finish", "give_up"]
    goal = tools.names(tools.build(caps, bodies["camera_01"].primitives, limits(), tools.GOAL))
    assert goal[-1] == "done" and "finish" in goal
    with pytest.raises(ValueError, match="no agent tools"):     # LiDAR tools come from the same builder in B5
        tools.build(tools.capabilities(bodies["lidar_01"]), bodies["lidar_01"].primitives, limits())


@pytest.mark.parametrize("params,ok", [
    ({"query": "red box"}, True), ({"query": "red box", "stop_m": 0.4}, True),
    ({"query": "red box", "stop_m": True}, False), ({"query": ""}, False), ({"query": "red; rm -rf"}, False),
    ({"label": "red"}, False), ({"query": "red box", "colour": "red"}, False), ({"query": "x" * 81}, False),
])
def test_find_params(params, ok):
    assert (find_object.find_params_problem(params) is None) is ok


def test_goal_params():
    assert find_object.goal_params_problem({"goal": "look around and tell me what is there"}) is None
    assert find_object.goal_params_problem({"goal": ""}) and find_object.goal_params_problem({"text": "x"})


def test_the_elapsed_bound_is_the_time_budget_plus_the_stop(bodies):
    env = base.SkillEnv(robot_id="camera_01", body=bodies["camera_01"], profile="laptop", root=ROOT)
    assert find_object.elapsed_bound(env) == limits().time_budget_s + find_object.END_MARGIN_S <= 600


# ------------------------------------------------------------------ the verifier refuses before it passes


def test_the_verifier_refuses_a_moving_car_and_an_old_frame_then_passes_a_fresh_one():
    sim = Sim(BOUNDS, objects=[{"label": "box", "colour": "red", "xy": (0.4, 0.0)}])
    rt = SimRuntime(sim)
    lim = limits()

    async def moving():
        return None, "a behaviour is running"
    rt.stationary_frame = moving
    out = asyncio.run(find_object.verify(rt, lim, "red box", "d1-0", {}, 0.35))
    assert out == {"verified": False, "why": "a behaviour is running"}

    async def still_at_future():
        return sim.t + 5.0, None                                # the detect frame will be older than this
    rt.stationary_frame = still_at_future
    out = asyncio.run(find_object.verify(rt, lim, "red box", "d1-0", {}, 0.35))
    assert out["verified"] is False and "older than the stationary frame" in out["why"]

    del rt.stationary_frame                                     # the real one (guard idle, nothing running)
    out = asyncio.run(find_object.verify(rt, lim, "red box", "d1-0", {}, 0.35))
    assert out["verified"] and out["frame_stamp"] >= out["stationary_frame"] and out["xy_odom"] == [0.4, 0.0]


# ------------------------------------------------------------------ the runtime's reads


UP = np.array([0.0, -math.cos(math.radians(12.0)), -math.sin(math.radians(12.0))])   # optical frame, pitch 12 deg
FWD = np.cross(np.cross(UP, [0, 0, 1.0]), UP)
FWD = FWD / np.linalg.norm(FWD)


def rot_about(axis, a):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * (k @ k)


def odom(x, y, yaw, lost=False):
    rot = rot_about(UP, yaw)
    left = np.cross(UP, FWD)
    p = x * FWD + y * left
    w = math.sqrt(max(0.0, 1 + rot[0, 0] + rot[1, 1] + rot[2, 2])) / 2
    q = {"w": w, "x": (rot[2, 1] - rot[1, 2]) / (4 * w), "y": (rot[0, 2] - rot[2, 0]) / (4 * w),
         "z": (rot[1, 0] - rot[0, 1]) / (4 * w)}
    return {"pose": {"pose": {"position": {"x": p[0], "y": p[1], "z": p[2]}, "orientation": q},
                     "covariance": [9999.0 if lost else 0.01] + [0.0] * 35}}


def test_the_odometry_pose_is_put_on_the_floor_with_the_camera_pitch():
    from hive_agent.calib import frames
    up = frames.up_from_pitch_roll(12.0, 0.0)
    pose = agent_runtime.floor_pose(odom(0.8, -0.3, math.radians(30)), up)
    assert (pose.x, pose.y, math.degrees(pose.yaw)) == pytest.approx((0.8, -0.3, 30.0), abs=1e-6)
    assert agent_runtime.floor_pose(odom(0.8, -0.3, 0.3, lost=True), up) is None


def test_refresh_reads_three_topics_and_reports_what_it_could_not_read():
    from agent_fakes import CFG, perception_doc

    class Car:
        def __init__(self):
            self.reads = []

        async def read(self, topic, mtype, timeout_ms):
            self.reads.append(topic)
            if topic == agent_runtime.VO_ODOM:
                raise TimeoutError("no odometry")
            data = perception_doc(1.5, stamp=1000.0) if topic == agent_runtime.PERCEPTION_STATE else \
                {"behavior": None, "vo": {"ok": True}, "guard_mode": "idle"}
            return SimpleNamespace(truncated=False, message={"data": json.dumps(data)})
    car = Car()
    rt = agent_runtime.CarRuntime(car, CFG, limits(), wall=lambda: 1000.3)
    snap = asyncio.run(rt.refresh())
    assert set(car.reads) == {agent_runtime.PERCEPTION_STATE, "/hive/behavior/state", agent_runtime.VO_ODOM}
    assert snap.perception_age_s == pytest.approx(0.3) and snap.pose is None and snap.vo_ok is False
    assert snap.problems and "odometry" in snap.problems[0] and snap.guard_mode == "idle"


def test_the_recording_client_logs_service_calls(tmp_path):
    class Client:
        async def service(self, name, stype, args):
            return SimpleNamespace(success=True, response={"ok": True, "result_json": "{}"})
    log = base.AttemptLog(tmp_path / "a.jsonl")
    asyncio.run(base.RecordingClient(Client(), log).service(agent_runtime.DETECT, "t", {"command": "detect"}))
    line = json.loads((tmp_path / "a.jsonl").read_text().splitlines()[0])
    assert line["tool"] == "ros2_service_call" and line["args"]["service"] == agent_runtime.DETECT and line["ok"]


def test_no_robot_ids_in_the_agent_package():
    for path in (ROOT / "hive_agent" / "hive_agent" / "agent").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not any(rid in text for rid in ("camera_01", "lidar_01", "gripper_01")), path


def test_the_runtime_waits_out_the_behaviour_nodes_pulses():
    from agent_fakes import CFG
    plain = agent_runtime.CarRuntime(None, CFG, limits())
    pulsed_cfg = {**CFG, "policy": {**CFG["policy"], "behavior.pulse_s": 0.3}}
    pulsed = agent_runtime.CarRuntime(None, pulsed_cfg, limits())
    settle = CFG["policy"]["calibration.settle_max_s"]
    expected = 1.0 / CFG["self"]["cruise"]["v_achieved_mps"]
    assert pulsed._timeout("drive", 1.0) - plain._timeout("drive", 1.0) == pytest.approx(
        math.ceil(expected / 0.3) * settle)


# ------------------------------------------------------------------ the fleet report's limits: built once per change


@pytest.fixture
def calib_repo(tmp_path):
    import shutil
    shutil.copytree(ROOT / "robots", tmp_path / "robots", ignore=shutil.ignore_patterns("*.self.yaml"))
    (tmp_path / "arena").mkdir()
    shutil.copy2(ROOT / "arena" / "policy.yaml", tmp_path / "arena" / "policy.yaml")
    return tmp_path


def _calibrate(root, date=None):
    from hive_agent.calib import overlay
    from test_calib import good_facts
    base_digest = load_body(root / "robots", "camera_01", "laptop", with_self=False).digest
    overlay.write_self(root, "camera_01", overlay.build("camera_01", "laptop", base_digest, good_facts(date=date)))


def _counted_builds(monkeypatch):
    calls = []
    real = find_object.behavior_config

    def counted(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)
    monkeypatch.setattr(find_object, "behavior_config", counted)
    return calls


def _camera_env(root):
    return base.SkillEnv(robot_id="camera_01", body=load_body(root / "robots", "camera_01", "laptop"),
                         profile="laptop", root=root)


def test_the_ready_limits_are_built_once_while_robots_and_the_policy_stay(calib_repo, monkeypatch):
    calls = _counted_builds(monkeypatch)
    env = _camera_env(calib_repo)
    for _ in range(3):
        with pytest.raises(ValueError, match="calibration_due"):
            find_object.ready_limits(env)
    assert len(calls) == 1                      # due: built once, refused from the cache after
    _calibrate(calib_repo)                      # robots/<id>.self.yaml written: a file changed
    first, again = find_object.ready_limits(env), find_object.ready_limits(env)
    assert len(calls) == 2 and first == again == find_object.goal_limits(env)[1]
    policy = calib_repo / "arena" / "policy.yaml"
    policy.write_text(policy.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")
    find_object.ready_limits(env)
    assert len(calls) == 4                      # the goal_limits above, then the policy's change


def test_a_calibration_that_ages_out_is_judged_again_without_a_file_change(calib_repo, monkeypatch):
    import datetime as dt
    from hive_agent.policy import load_policy, policy_path
    max_age_h = load_policy(policy_path(calib_repo)).value("calibration.max_age_h")
    now = dt.datetime.now(dt.timezone.utc)
    _calibrate(calib_repo, date=(now - dt.timedelta(hours=max_age_h - 1)).isoformat())
    calls = _counted_builds(monkeypatch)
    env = _camera_env(calib_repo)
    assert find_object.ready_limits(env, now=now) is not None
    assert find_object.ready_limits(env, now=now + dt.timedelta(minutes=30)) is not None
    assert len(calls) == 1
    later = now + dt.timedelta(hours=2)         # older than calibration.max_age_h now
    for _ in range(2):
        with pytest.raises(ValueError, match="older than calibration.max_age_h"):
            find_object.ready_limits(env, now=later)
    assert len(calls) == 2


def test_the_agent_skills_judge_their_readiness_on_the_cached_limits(calib_repo, monkeypatch):
    calls = _counted_builds(monkeypatch)
    env = _camera_env(calib_repo)
    skills = registry.table(env)
    for _ in range(3):
        for name in ("find_object", "pursue_goal"):
            code, message = skills[name][2]({}, None)          # the precheck: calibration first, no health read
            assert code == "calibration_due" and "scripts/calibrate.py" in message
    assert len(calls) == 1                      # both skills, three rounds: one build


def test_the_model_client_waits_agent_llm_timeout_s_for_a_call(bodies):
    from hive_agent.llm import client as lc
    cfg = lc.load_config({lc.BASE_VAR: "http://127.0.0.1:9/v1", lc.MODEL_VAR: "m", lc.KEY_VAR: ""}, None)
    env = base.SkillEnv(robot_id="camera_01", body=bodies["camera_01"], profile="laptop", root=ROOT, llm_config=cfg)
    model = find_object.model_client(env, limits(), log=None)
    assert model._timeout == limits().llm_timeout_s
    assert find_object.model_client(base.SkillEnv(robot_id="camera_01", body=bodies["camera_01"], profile="laptop",
                                                  root=ROOT), limits(), log=None) is None



def test_the_verifier_waits_briefly_for_a_perception_frame_after_the_robot_settles():
    """B4 gate runs 15 (b) and 17 (c): the first finish after an approach answered "no perception frame" (the state
    read right after settling had none); a look and the same finish after it passed. The runtime now reads again for
    up to the perception staleness bound before it says so."""
    from hive_agent.agent.world import Snapshot
    sim = Sim(BOUNDS, objects=[{"label": "box", "colour": "red", "xy": (0.4, 0.0)}])
    rt = SimRuntime(sim)
    real, calls = rt.refresh, {"n": 0}

    async def gap_after_settling():
        calls["n"] += 1
        snap = await real()
        if calls["n"] == 2:                                     # the read after the rest: no perception state
            snap = Snapshot(snap.t, None, None, snap.behavior, snap.pose, snap.vo_ok, snap.guard_mode)
            rt.last = snap
        return snap
    rt.refresh = gap_after_settling
    stamp, why = asyncio.run(rt.stationary_frame())
    assert why is None and stamp is not None and calls["n"] >= 3
