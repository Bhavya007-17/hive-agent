"""B3: the wiring around self-calibration and behaviours (configs, params, emulator texture, cross-checks, port)."""
import asyncio
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

import arena
import body
import car_params
import gen_agenticros_config as gen
import perception_params
from hive_agent.act import behavior as port
from hive_agent.body import loader, schema
from hive_agent.calib import crosscheck, frames, overlay
from hive_agent.core import instance
from hive_agent.perception import freespace
from hive_agent.perception.depth import Floor

ROOT = Path(__file__).resolve().parents[2]
CAM = "camera_01"     # isolation-ok: B3's camera robot (drive + camera + depth)
LIDAR = "lidar_01"    # isolation-ok: a robot without camera + depth


# ------------------------------------------------------------------------------------------ schema and body


def test_new_self_measured_keys_exist_and_only_in_the_self_overlay():
    for key in ("camera.roll_deg", "response.v_sign", "response.w_coast_s", "camera.mount_x_m"):
        assert key in schema.SELF_MEASURED_KEYS and key in schema.FACT_TYPES
    assert len(schema.FACT_TYPES) == 97 and tuple(body.FACT_TYPES) == tuple(schema.FACT_TYPES)
    assert schema.sanity_problems({"response.v_sign": 0}) == ["fact 'response.v_sign': value must be +1 or -1, got 0"]
    assert schema.sanity_problems({"response.v_sign": -1}) == []


def test_behavior_primitive_needs_drive_camera_and_depth():
    binding = schema.PRIMITIVE_BINDINGS["behavior"]
    assert (binding.capability, binding.feature, binding.also) == ("behavior", "drive", ("camera", "depth"))
    cam = loader.load_body(ROOT / "robots", CAM, "laptop")
    assert "behavior" in cam.primitives and schema.binding_problems(cam.model) == []


def test_emulator_never_reads_the_self_overlay(tmp_path):
    shutil.copytree(ROOT / "robots", tmp_path / "robots", ignore=shutil.ignore_patterns("*.self.yaml"))
    (tmp_path / "arena").mkdir()
    shutil.copy2(ROOT / "arena" / "policy.yaml", tmp_path / "arena")
    base = loader.load_body(tmp_path / "robots", CAM, "laptop", with_self=False)
    facts = {"drive.motor_time_constant_s": overlay.self_fact(0.365, "t", "runs/calib/x", overlay.now_iso(), CAM)}
    (tmp_path / "robots" / f"{CAM}.self.yaml").write_text(
        yaml.safe_dump(overlay.build(CAM, "laptop", base.digest, facts)))
    agent_view = body.resolve(tmp_path / "robots", CAM, "laptop")
    emulator_view = body.resolve(tmp_path / "robots", CAM, "laptop", for_emulator=True)
    assert agent_view["drive.motor_time_constant_s"]["value"] == 0.365
    assert emulator_view["drive.motor_time_constant_s"]["value"] == 0.15      # the emulated truth stays
    assert not any(key.startswith(("response.", "deadband.")) for key in emulator_view)


# ------------------------------------------------------------------------------------------ AgenticROS wiring


def test_behavior_capability_only_for_a_body_with_the_primitive():
    cam = car_params.resolve(ROOT, CAM, "laptop")
    lidar = car_params.resolve(ROOT, LIDAR, "laptop")
    assert "behavior" in gen.allowlist_for(cam) and "behavior" not in gen.allowlist_for(lidar)
    config = gen.build_config(cam)
    assert "behavior" in config["robots"][0]["capabilities"]
    bad = dict(cam, primitives=[p for p in cam["primitives"] if p != "behavior"])
    assert gen.config_problems(config, bad), "a config allowing behavior for a body without it must be refused"
    package = json.loads((ROOT / gen.SKILL_PATH / "package.json").read_text())
    capability = next(c for c in package["synapse"]["capabilities"] if c["id"] == "behavior")
    assert capability["implementation"] == {"kind": "external_ros_node", "service": port.START,
                                            "msg_type": port.SERVICE_TYPE}


def test_generated_laptop_config_is_current():
    assert gen.main(["--profile", "laptop", "--check"], environ={"HIVE_FLEET": "laptop"}) == 0


def test_instance_service_allowlist_follows_the_primitive():
    cam = loader.load_body(ROOT / "robots", CAM, "laptop")
    lidar = loader.load_body(ROOT / "robots", LIDAR, "laptop")
    assert instance.service_allowlist(cam) == {"/hive/behavior/start": "hive_interfaces/srv/FleetControl",
                                               "/hive/behavior/cancel": "hive_interfaces/srv/FleetControl",
                                               # B4: the agent's look and approach (agent/runtime.py SERVICES)
                                               "/hive/perception/detect": "hive_interfaces/srv/FleetControl",
                                               "/hive/perception/track": "hive_interfaces/srv/FleetControl",
                                               # the look's scene description (a vision model's words)
                                               "/hive/perception/describe": "hive_interfaces/srv/FleetControl"}
    assert instance.service_allowlist(lidar) == {}


class FakeCar:
    def __init__(self, answers, states):
        self.answers, self.states, self.calls = list(answers), list(states), []

    async def service(self, name, type, args=None):
        self.calls.append((name, type, args))
        return SimpleNamespace(success=True, response=self.answers.pop(0))

    async def read(self, topic, type, timeout_ms):
        self.calls.append((topic, type))
        return SimpleNamespace(message={"data": json.dumps(self.states.pop(0))})


def test_behavior_port_refusal_then_run():
    refused = FakeCar([{"ok": False, "result_json": json.dumps({"code": "calibration_due", "error": "x"})}], [])
    with pytest.raises(port.BehaviorRefused, match="calibration_due"):
        asyncio.run(port.start(refused, "turn", 90))
    assert refused.calls[0] == (port.START, port.SERVICE_TYPE, {"command": "turn", "args_json": '{"deg": 90}'})
    running = {"behavior": {"id": "b1", "status": "running"}, "last": None}
    done = {"behavior": {"id": "b1", "status": "succeeded", "achieved": 90.4}, "last": None}
    car = FakeCar([{"ok": True, "result_json": json.dumps({"id": "b1", "mode": "closed_loop"})}], [running, done])
    final = asyncio.run(port.run(car, "turn", 90, timeout_s=5, poll_s=0.0))
    assert final["achieved"] == 90.4 and car.calls[1] == (port.STATE, port.STATE_TYPE)


# ------------------------------------------------------------------------------------------ perception + VO


def test_vo_args_name_the_registered_streams():
    doc = perception_params.build(ROOT, CAM, "laptop")
    args = perception_params.vo_args(doc)
    assert f"frame_id:={doc['image']['frame_id']}" in args and "publish_tf:=false" in args
    # B3: the odometry reads the perception node's local relay of the registered streams (one Wi-Fi copy)
    assert doc["vo"]["relay"] == perception_params.RELAY
    assert f"rgb/image:={perception_params.RELAY['color']}" in args
    assert f"depth/image:={perception_params.RELAY['depth']}" in args
    assert "Odom/ResetCountdown:='1'" in args and "odom:=/hive/vo/odom" in args


def test_freespace_view_needs_no_width():
    floor = Floor(normal=(0.0, -1.0, 0.0), d=0.12, inlier_share=1.0, inliers=10, tilt_deg=0.0)
    obstacle = np.array([[0.3, 0.0, 1.0], [0.0, 0.0, 2.0]])     # a point 0.3 m to the right at 1 m, one ahead at 2 m
    floor_pts = np.array([[0.0, 0.12, z] for z in np.arange(0.3, 2.5, 0.1)])
    fs = freespace.free_space(np.vstack([obstacle, floor_pts]), floor, hfov_deg=69, sector_deg=5,
                              floor_clear_m=0.03, head_clear_m=0.05, floor_tol_m=0.02, width_m=None)
    assert fs.corridor is None
    assert fs.view == {"clear_m": 1.0, "nearest_obstacle_m": 1.0, "floor_seen_m": 2.4, "limited_by": "obstacle"}
    narrow = freespace.free_space(np.vstack([obstacle, floor_pts]), floor, hfov_deg=69, sector_deg=5,
                                  floor_clear_m=0.03, head_clear_m=0.05, floor_tol_m=0.02, width_m=0.22)
    assert narrow.corridor["clear_m"] == 2.0   # the side point is outside a 0.22 m corridor, not outside the view


def test_perception_state_carries_vo():
    from hive_agent.perception.core import PerceptionCore
    params = perception_params.build(ROOT, CAM, "laptop")
    clock = [100.0]
    core = PerceptionCore(params, detector=None, clock=lambda: clock[0])
    assert core.state()["vo"] is None
    core.on_vo(99.9, False, 120, 300, 800)
    assert core.state()["vo"] == {"ok": True, "lost": False, "inliers": 120, "matches": 300, "features": 800,
                                  "frame_stamp": 99.9, "age_s": 0.0}
    clock[0] += params["vo"]["stale_s"] + 0.1
    assert core.state()["vo"]["ok"] is False


# ------------------------------------------------------------------------------------------ emulator texture


def test_arena_texture_is_validated():
    data = yaml.safe_load((ROOT / "arena" / "arena.laptop.yaml").read_text())
    data["surfaces"]["texture"] = {"cell_m": 0.05, "shade": 1.5}
    assert any("shade must be < 1" in p for p in arena._surface_problems(data["surfaces"]))
    assert arena._texture_problems({"cell_m": 0.05}) and arena._texture_problems({"cell_m": -1, "shade": 0.2})
    assert arena._texture_problems({"cell_m": 0.05, "shade": 0.25}) == []


def scene_and_params():
    from hive_car_emulator.camera import CameraParams
    from hive_car_emulator.world import World
    import emulator_config
    return World(emulator_config.build(ROOT), 0).scene().without(CAM), CameraParams(640, 480, 69.0, 0.0, "rgb8")


def test_texture_is_grey_only_and_anchored():
    from dataclasses import replace
    from hive_car_emulator.camera import CameraPose, render_with_depth
    scene, params = scene_and_params()
    pose = CameraPose(2.8, 1.6, 0.12, 0.0, math.radians(12))
    rng = np.random.default_rng(0)
    plain, d0 = render_with_depth(replace(scene, texture=None), pose, params, rng)
    tex, d1 = render_with_depth(scene, pose, params, rng)
    assert np.array_equal(d0, d1)                                   # the texture never changes depth
    assert tex.std() > plain.std()
    ratio = tex[400:, :, 0].astype(float) / np.maximum(plain[400:, :, 0], 1)
    assert np.allclose(tex[400:, :, 0] / np.maximum(tex[400:, :, 1], 1),
                       plain[400:, :, 0] / np.maximum(plain[400:, :, 1], 1), atol=0.05)   # hue kept
    assert 0.7 < ratio.min() and ratio.max() < 1.3
    again = render_with_depth(scene, pose, params, np.random.default_rng(0))[0]
    assert np.array_equal(again, tex)                               # anchored, seeded


def test_homography_yaw_cross_check_on_rendered_frames():
    from hive_car_emulator.camera import CameraPose, render_with_depth
    scene, params = scene_and_params()
    k = np.array([[params.focal_px, 0, 319.5], [0, params.focal_px, 239.5], [0, 0, 1]])
    up = frames.up_from_pitch_roll(12.0, 0.0)
    rng = np.random.default_rng(0)
    for r_axis in (0.0, 0.10):
        imgs, deps = [], []
        for i in range(8):
            yaw = math.radians(8.0 * i)
            img, dep = render_with_depth(scene, CameraPose(2.8 + r_axis * math.cos(yaw), 1.6 + r_axis * math.sin(yaw),
                                                           0.12, yaw, math.radians(12)), params, rng)
            imgs.append(img)
            deps.append(dep)
        refined = crosscheck.homography_yaw(imgs, k, up, 20, depths=deps, r_axis=r_axis)
        assert math.degrees(refined.yaw_rad) == pytest.approx(56.0, abs=1.0), r_axis
    raw = crosscheck.homography_yaw(imgs, k, up, 20)
    assert math.degrees(raw.yaw_rad) > 57.0          # the camera off the turn axis: the raw homography reads more
    blank = [np.zeros((480, 640, 3), np.uint8)] * 2
    assert crosscheck.homography_yaw(blank, k, up, 20).yaw_rad is None


def test_wall_distance_reads_the_central_band():
    k = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    up = frames.up_from_pitch_roll(0.0, 0.0)
    depth = np.zeros((240, 320))
    depth[:100, :] = 1.5                       # a wall above the floor rows (the camera is level, 0.12 m up)
    got = crosscheck.wall_distance(depth, k, up, 0.12, band_frac=0.2, floor_clear_m=0.03, min_points=20)
    assert got.distance_m == pytest.approx(1.5)
    none = crosscheck.wall_distance(np.zeros((240, 320)), k, up, 0.12, band_frac=0.2, floor_clear_m=0.03,
                                    min_points=20)
    assert none.distance_m is None and "no depth" in none.why


def test_calibrate_names_a_vo_dropout_while_it_waits_for_rest():
    import time as _time
    import calibrate
    from hive_agent.policy import load_policy, policy_path

    class Silent:
        def latest_vo(self):
            return (0.0, _time.monotonic() - 5.0, None, (0, 0, 0), False)   # the newest reading is 5 s old

        def vo_since(self, t):
            return []
    cal = calibrate.Calibration(ROOT, CAM, "laptop", Silent(), {"camera": {"rate_hz": 5.0}},
                                load_policy(policy_path(ROOT)), Path("/tmp"))
    cal.noise = {"v": 0.001, "w": 0.001}
    with pytest.raises(calibrate.Refused, match="VO dropout while waiting for rest"):
        cal.wait_rest(None, "v", _time.monotonic(), "ramp_v_7")


def test_calibrate_waits_for_discovery_before_refusing():
    """B3, at the real car: the guard's state came after the 1.5 s first waited; a first reading is waited for."""
    import calibrate
    clock = [0.0]
    values = iter([None, None, None, {"mode": "idle"}])
    got = calibrate.wait_seen(lambda: next(values), 15.0, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                              clock=lambda: clock[0])
    assert got == {"mode": "idle"} and clock[0] == pytest.approx(0.3)
    clock[0] = 0.0
    assert calibrate.wait_seen(lambda: None, 1.0, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                               clock=lambda: clock[0]) is None
    assert clock[0] >= 1.0


def test_calibrate_fits_each_forward_step_into_the_room():
    """B3, at the real car: a fixed step at the speed cap needed 0.45 m the field did not have. A forward step is
    cut to fit the bumper's clearance at the speed measured so far (the cap before any), and refused under
    calibration.min_step_s."""
    import calibrate
    from hive_agent.policy import load_policy, policy_path
    pol = load_policy(policy_path(ROOT))
    cfg = {"camera": {"rate_hz": 15.0}, "caps": {"v_max_mps": 0.3, "w_max_radps": 2.0}, "wheel_base_m": 0.2032,
           "bumper": {"margin_m": pol.value("calibration.margin_m"), "front_offset_m": None}}
    cal = calibrate.Calibration(ROOT, CAM, "desktop", None, cfg, pol, Path("/tmp"))
    clear = [cfg["bumper"]["margin_m"] + 0.285]                 # 0.285 m past the margin, as at the real car
    cal.clearance = lambda: (clear[0], "view", None)
    assert cal.forward_speed("v", 0.01) == 0.3                 # nothing measured: the speed cap
    m = cfg["bumper"]["margin_m"]
    T, _ = cal.room("v", 0.01, "ramp_v_0")
    assert T == pytest.approx(0.285 / (2 * 0.3), abs=1e-3)
    cal.speeds["v"].append((0.01, 0.112))                     # the real car: 0.01 m/s moved it at 0.112 m/s
    assert cal.forward_speed("v", 0.02) == pytest.approx(0.224)
    assert cal.room("v", 0.01, "l0")[0] == 0.5                # room for a full step at the measured speed
    assert cal.forward_speed("w", 0.05) == pytest.approx(2.0 * 0.2032 / 2)   # a pivot creeps at rate x b / 2
    clear[0] = m + 0.05
    with pytest.raises(calibrate.RoomRefused, match="no room for a forward step"):
        cal.room("v", 0.02, "l1")
    cal.clearance = lambda: (None, "view", "no perception state")
    with pytest.raises(calibrate.Refused, match="bumper blind"):
        cal.room("v", 0.01, "l0")



def test_the_largest_command_that_fits_the_room():
    import calibrate
    from hive_agent.policy import load_policy, policy_path
    pol = load_policy(policy_path(ROOT))
    cfg = {"camera": {"rate_hz": 15.0}, "caps": {"v_max_mps": 0.3, "w_max_radps": 2.0}, "wheel_base_m": 0.2032,
           "bumper": {"margin_m": pol.value("calibration.margin_m"), "front_offset_m": None}}
    cal = calibrate.Calibration(ROOT, CAM, "desktop", None, cfg, pol, Path("/tmp"))
    cal.clearance = lambda: (0.315, "view", None)
    assert cal.largest_fitting("v") is None                    # nothing measured yet
    cal.speeds["v"].append((0.01, 0.226))                     # the real car: 11.3 cm in a 0.5 s step at 0.01 m/s
    c = cal.largest_fitting("v")
    m = cfg["bumper"]["margin_m"]
    assert c == pytest.approx(0.01 * ((0.315 - m) / 0.4) / 0.226, rel=1e-6)   # a 0.2 s step fits there
    assert cal.room("v", c, "l1")[0] == pytest.approx(0.2, abs=1e-3)
    assert pol.value("calibration.margin_m") == 0.02 and pol.value("behavior.margin_m") == 0.02   # the user's calls
    assert pol.value("depth_bumper.margin_m") == 0.02 and pol.value("agent.turn_room_m") == 0.02  # 2026-12-05



def test_a_mission_step_saves_its_frames(tmp_path):
    import numpy as np
    import move_mission
    images = [np.zeros((4, 6, 3), np.uint8), np.ones((4, 6, 3), np.uint8)]
    depths = [np.full((4, 6), 1.5), np.full((4, 6), 1.4)]
    path = move_mission.save_frames(tmp_path / "frames_0_turn.npz", images, depths, [300.0, 0, 3, 0, 300.0, 2, 0, 0, 1])
    data = np.load(path)
    assert data["color"].shape == (2, 4, 6, 3) and data["depth"].shape == (2, 4, 6) and data["k"][0] == 300.0
    assert move_mission.save_frames(tmp_path / "none.npz", [], None, None) is None



def test_a_turn_step_is_cut_to_the_largest_turn_policy_allows():
    """B3, the real camera car: a 0.5 s pivot at the slowest command turned 0.84 rad (48 deg) and VO lost track."""
    import math
    import calibrate
    from hive_agent.policy import load_policy, policy_path
    pol = load_policy(policy_path(ROOT))
    cfg = {"camera": {"rate_hz": 15.0}, "caps": {"v_max_mps": 0.3, "w_max_radps": 2.0}, "wheel_base_m": 0.2032,
           "bumper": {"margin_m": pol.value("calibration.margin_m"), "front_offset_m": None}}
    cal = calibrate.Calibration(ROOT, CAM, "desktop", None, cfg, pol, Path("/tmp"))
    deg = cal.p("calibration.max_turn_step_deg")
    assert cal.turn_cap(0.05) == pytest.approx(max(0.2, math.radians(deg) / 2.0))   # nothing measured: the cap
    cal.speeds["w"].append((0.05, 0.837 / 0.5))                                     # the real car's first pivot
    assert cal.turn_cap(0.05) == pytest.approx(max(0.2, math.radians(deg) / 1.674), rel=1e-3)
    cal.speeds["w"].append((0.05, 0.2))                                             # a slow car: the 0.5 s step
    assert cal.turn_cap(0.05) == pytest.approx(math.radians(deg) / 1.674, rel=1e-3)  # the fastest measured counts



def test_the_vo_kill_waits_for_the_behaviours_start(tmp_path):
    """B3 gate f: the kill came at a fixed 5 s from the mission's launch and twice landed before the turn began."""
    import threading
    import time
    import b3_checks
    log = tmp_path / "behavior.log"
    log.write_text("[INFO] [1] [hive_behavior]: camera_01 (laptop): calibrated True\n"
                   "[INFO] [2] [hive_behavior]: start b1: turn 90.0 (closed_loop)\n", encoding="utf-8")
    skip = 2
    assert not b3_checks.wait_for_start(log, skip, 0.2)          # an old start does not count

    def later():
        time.sleep(0.2)
        with log.open("a", encoding="utf-8") as f:
            f.write("[INFO] [3] [hive_behavior]: start b2: turn 270.0 (closed_loop)\n")
    threading.Thread(target=later).start()
    t0 = time.monotonic()
    assert b3_checks.wait_for_start(log, skip, 5.0) and 0.15 < time.monotonic() - t0 < 2.0
