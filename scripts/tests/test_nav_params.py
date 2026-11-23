"""Tests for scripts/nav_params.py: the A6 nav stack parameters of one car.

Falsification first: every refusal (an unknown fact the stack needs, a body without slam, no start mark, a frame
collision) is shown on a temp root (copies of the real fleet files, robots/ and arena/) with one deliberate break,
before the real lidar_01 is built. The built files are then checked for the rules of the phase: no AMCL, the final
velocity on the guard's /hive/cmd_vel_nav, RPP's minimum speeds at the floor, allow_unknown, slam at 0.05 m, ICP
2D starting on the start mark."""
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import nav_params

REPO = Path(__file__).resolve().parents[2]
NAV_PY = REPO / "scripts" / "nav_params.py"
LAPTOP = {"HIVE_FLEET": "laptop"}
needs_ros_files = pytest.mark.skipif(not (nav_params.NAV2_BASE.is_file() and nav_params.SLAM_BASE.is_file()),
                                     reason="Nav2 / slam_toolbox parameter files are not installed")


def copy_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    for name in ("robots", "arena"):
        shutil.copytree(REPO / name, root / name)
    return root


def edit_yaml(path, change):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(change(data), sort_keys=False), encoding="utf-8")


def unknown_fact(key):
    """A change of robots/lidar_01.emulated.yaml that leaves fact `key` unknown on the laptop."""
    return lambda d: {**d, "facts": {k: v for k, v in d["facts"].items() if k != key}}


# ---------------------------------------------------------------- refusals first

UNKNOWN = ["lidar.mount_x_m", "lidar.mount_yaw_rad", "body.length_m", "body.width_m", "lidar.rate_hz",
           "deadband.wheel_start_mps"]


@needs_ros_files
@pytest.mark.parametrize("key", UNKNOWN)
def test_an_unknown_fact_the_stack_needs_is_refused(tmp_path, key):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "lidar_01.emulated.yaml", unknown_fact(key))
    with pytest.raises(nav_params.NavParamsError) as info:
        nav_params.build(root, "lidar_01", "laptop")
    print("REJECTED: " + str(info.value))
    assert key in str(info.value) and "unknown" in str(info.value)


@needs_ros_files
def test_the_desktop_never_takes_the_emulated_mount(tmp_path):
    with pytest.raises(nav_params.NavParamsError) as info:
        nav_params.build(REPO, "lidar_01", "desktop")
    print("REJECTED: " + str(info.value))
    assert "unknown" in str(info.value) or "placeholder" in str(info.value)


@needs_ros_files
def test_no_start_mark_is_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml",
              lambda d: {**d, "start_poses": {k: v for k, v in d["start_poses"].items() if k != "lidar_01"}})
    with pytest.raises(nav_params.NavParamsError, match="start_poses.lidar_01"):
        nav_params.build(root, "lidar_01", "laptop")


@needs_ros_files
def test_a_body_without_slam_is_refused(tmp_path):
    with pytest.raises(nav_params.NavParamsError, match="localization.method is 'none'"):
        nav_params.build(REPO, "camera_01", "laptop")


@needs_ros_files
def test_a_base_frame_that_collides_with_the_stack_is_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "lidar_01.yaml",
              lambda d: {**d, "frames": {"base": {**d["frames"]["base"], "value": "odom"}}})
    with pytest.raises(nav_params.NavParamsError, match="collides"):
        nav_params.build(root, "lidar_01", "laptop")


@needs_ros_files
def test_the_cli_refuses_and_writes_nothing(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "lidar_01.emulated.yaml", unknown_fact("lidar.mount_y_m"))
    out = tmp_path / "out"
    proc = subprocess.run([sys.executable, str(NAV_PY), "--root", str(root), "build", "lidar_01", "--out", str(out)],
                          capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **LAPTOP})
    assert proc.returncode == 1 and "REFUSED" in proc.stderr and "lidar.mount_y_m" in proc.stderr
    assert not out.exists()


# ---------------------------------------------------------------- the real car


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    if not (nav_params.NAV2_BASE.is_file() and nav_params.SLAM_BASE.is_file()):
        pytest.skip("Nav2 / slam_toolbox parameter files are not installed")
    out = tmp_path_factory.mktemp("nav")
    meta, docs = nav_params.build(REPO, "lidar_01", "laptop")
    doc = nav_params.write(out, meta, docs)
    return doc, {name: yaml.safe_load((out / name).read_text(encoding="utf-8")) for name in nav_params.FILES}, out


def test_meta_names_the_frames_mount_start_and_evidence(built):
    doc, _, out = built
    assert doc["schema"] == "hive.nav-params.v1" and doc["domain_id"] == 92
    assert doc["frames"] == {"map": "map", "odom": "odom", "base": "base_footprint", "base_link": "base_link",
                             "laser": "laser"}
    assert doc["mount"] == {"x": 0.0, "y": 0.0, "yaw": math.pi}
    assert doc["start_pose"] == {"x": 0.55, "y": 1.5, "yaw": 0.0, "source": "arena/arena.laptop.yaml "
                                                                            "start_poses.lidar_01"}
    assert doc["inputs"]["lidar.mount_yaw_rad"]["evidence"] == "emulated"
    assert doc["inputs"]["frames.base"]["evidence"] == "inferred"
    assert doc["cmd_vel_out"] == "/hive/cmd_vel_nav"
    for name, sha in doc["files"].items():
        import hashlib
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha


def test_icp_is_2d_on_the_base_frame_from_the_start_mark(built):
    _, files, _ = built
    p = files["icp.yaml"]["icp_odometry"]["ros__parameters"]
    assert p["frame_id"] == "base_footprint" and p["odom_frame_id"] == "odom" and p["publish_tf"] is True
    assert p["Reg/Force3DoF"] == "true" and p["initial_pose"] == "0.55 1.5 0 0 0 0.0"


def test_slam_is_online_mapping_at_5_cm_on_the_base_frame(built):
    _, files, _ = built
    p = files["slam.yaml"]["slam_toolbox"]["ros__parameters"]
    assert p["mode"] == "mapping" and p["resolution"] == 0.05
    assert (p["map_frame"], p["odom_frame"], p["base_frame"], p["scan_topic"]) == ("map", "odom", "base_footprint",
                                                                                 "/scan")
    assert "map_file_name" not in p and "map_start_pose" not in p


def test_nav2_has_no_amcl_and_ends_on_the_guard_nav_input(built):
    _, files, _ = built
    nav = files["nav2.yaml"]
    assert "amcl" not in nav and "map_server" not in nav
    cm = nav["collision_monitor"]["ros__parameters"]
    assert cm["cmd_vel_out_topic"] == "/hive/cmd_vel_nav" and cm["base_frame_id"] == "base_footprint"
    # base_shift_correction waits for a TF at "now" on every velocity, and the ICP odom TF is ~0.17 s old:
    # it held each command ~0.3 s and passed 3.5 Hz (2026-11-22), the car turned ~0.24 rad past a stop
    assert cm["base_shift_correction"] is False
    text = json.dumps(nav)
    assert '"cmd_vel"' not in text.replace('"cmd_vel_in_topic"', "").replace('"cmd_vel_out_topic"', "")


def test_rpp_is_tuned_around_the_floor(built):
    doc, files, _ = built
    c = files["nav2.yaml"]["controller_server"]["ros__parameters"]
    rpp = c["FollowPath"]
    assert rpp["plugin"] == "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController"
    floor = doc["derived"]["floor_mps"]
    assert floor == 0.15
    assert rpp["min_approach_linear_velocity"] == floor and rpp["regulated_linear_scaling_min_speed"] == floor
    spin = 2 * floor / 0.2032
    assert spin <= rpp["rotate_to_heading_angular_vel"] <= 2.0
    assert floor <= rpp["desired_linear_vel"] <= 0.30
    assert rpp["allow_reversing"] is False
    goal = c["general_goal_checker"]
    assert goal["xy_goal_tolerance"] < 0.2 and goal["yaw_goal_tolerance"] < 0.3  # inside navigate_to's verifier
    # a car that reaches the goal already heading within the tolerance does not spin, so it stops up to the
    # tolerance off (0.197 rad at 0.25, 2026-11-22): 0.1 rad of the verifier's 0.3 stays for SLAM's error
    assert goal["yaw_goal_tolerance"] <= 0.2


def test_planner_allows_unknown_and_costmaps_use_the_body_footprint(built):
    _, files, _ = built
    nav = files["nav2.yaml"]
    assert nav["planner_server"]["ros__parameters"]["GridBased"]["allow_unknown"] is True
    for name in ("local_costmap", "global_costmap"):
        cm = nav[name][name]["ros__parameters"]
        assert cm["robot_base_frame"] == "base_footprint" and "robot_radius" not in cm
        assert json.loads(cm["footprint"]) == [[0.13, 0.11], [0.13, -0.11], [-0.13, -0.11], [-0.13, 0.11]]
    assert nav["global_costmap"]["global_costmap"]["ros__parameters"]["track_unknown_space"] is True
    vs = nav["velocity_smoother"]["ros__parameters"]
    assert vs["max_velocity"] == [0.3, 0.0, 2.0] and vs["feedback"] == "OPEN_LOOP"


def test_pose_publisher_params(built):
    _, files, _ = built
    p = files["pose.yaml"]["hive_pose_publisher"]["ros__parameters"]
    assert p["rate_hz"] == 5.0 and p["pose_topic"] == "/hive/robot_pose"
    assert p["state_topic"] == "/hive/localization_state"
    assert p["max_age_s"] == round(5 / 7.2, 3)
    assert p["epoch_file"].endswith("runs/nav/laptop/lidar_01/epoch")


def test_the_cli_builds_the_real_car(tmp_path):
    if not nav_params.NAV2_BASE.is_file():
        pytest.skip("Nav2 is not installed")
    proc = subprocess.run([sys.executable, str(NAV_PY), "build", "lidar_01", "--out", str(tmp_path)],
                          capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **LAPTOP})
    assert proc.returncode == 0, proc.stderr
    assert "start 0.55 1.5 0" in proc.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(nav_params.FILES + ("nav-params.json",))


def test_the_agents_pose_sensors_are_the_nav_stacks_topics():
    from hive_agent.body.schema import POSE_SENSORS
    sensors = {sid: (topic, mtype, rate) for sid, _, topic, mtype, rate in POSE_SENSORS["slam"]}
    assert sensors == {
        "robot_pose": (nav_params.POSE_TOPIC, "geometry_msgs/msg/PoseStamped", nav_params.POSE_RATE_HZ),
        "localization": (nav_params.STATE_TOPIC, "std_msgs/msg/String", nav_params.POSE_RATE_HZ),
    }
