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

import body
import nav_params
import track_params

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


def unknown_body(key):
    """A change of a body file that leaves its body.<name> fact unknown (B3: the footprints come from the URDFs)."""
    name = key.split(".", 1)[1]
    return lambda d: {**d, "body": {**d["body"], name: {"value": None, "evidence": {"class": "unknown"}}}}


def make_unknown(root, robot, key):
    if key.startswith("body."):
        edit_yaml(root / "robots" / f"{robot}.yaml", unknown_body(key))
    else:
        edit_yaml(root / "robots" / f"{robot}.emulated.yaml", unknown_fact(key))


# ---------------------------------------------------------------- refusals first

UNKNOWN = ["lidar.mount_x_m", "lidar.mount_yaw_rad", "body.length_m", "body.width_m", "lidar.rate_hz",
           "deadband.wheel_start_mps"]


@needs_ros_files
@pytest.mark.parametrize("key", UNKNOWN)
def test_an_unknown_fact_the_stack_needs_is_refused(tmp_path, key):
    root = copy_root(tmp_path)
    make_unknown(root, "lidar_01", key)
    with pytest.raises(nav_params.NavParamsError) as info:
        nav_params.build(root, "lidar_01", "laptop")
    print("REJECTED: " + str(info.value))
    assert key in str(info.value) and "unknown" in str(info.value)


@needs_ros_files
def test_the_desktop_never_takes_the_emulated_mount(tmp_path):
    with pytest.raises(nav_params.NavParamsError) as info:
        nav_params.build(REPO, "lidar_01", "desktop")
    print("REJECTED: " + str(info.value))
    # B1: the real lidar_01 is filled in; the desktop has no arena file yet, so the build stops there or at the mount
    assert "unknown" in str(info.value) or "arena.desktop.yaml" in str(info.value)
    facts = body.resolve(REPO / "robots", "lidar_01", "desktop")
    assert all(facts[k]["value"] is None and facts[k]["evidence"] == "unknown"
               for k in ("lidar.mount_x_m", "lidar.mount_y_m", "lidar.mount_yaw_rad"))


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
    assert doc["schema"] == "hive.nav-params.v1" and doc["domain_id"] == 43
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


@pytest.mark.parametrize("body", ["built", "tracked"])
def test_the_bt_waits_for_a_loaded_server_to_acknowledge_a_goal(body, request):
    # The base's default_server_timeout is 20 ms: with three emulated cars, ICP, SLAM and two Nav2 stacks on the
    # laptop, planner_server acknowledged a 1 Hz replan later than that twice in 53 runs, and the BT aborted the
    # goal (goal_status 6, error_code 0) with the planner healthy (runs/nav 20261124T053314Z, 20261128T200106Z)
    nav = request.getfixturevalue(body)[1]["nav2.yaml"]
    bt = nav["bt_navigator"]["ros__parameters"]
    assert bt["default_server_timeout"] == nav_params.BT_SERVER_TIMEOUT_MS == 250
    assert bt["wait_for_service_timeout"] >= bt["default_server_timeout"]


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
        assert json.loads(cm["footprint"]) == [[0.13175, 0.0835], [0.13175, -0.0835], [-0.13175, -0.0835], [-0.13175, 0.0835]]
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


# ---------------------------------------------------------------- A10: a tracked body (gripper_01)
# Its nav stack has no SLAM, no ICP and no pose publisher: map_server serves the static map its peer localizer
# snapshotted at track_up (runs/track/<stamp>/<robot>/map.yaml, checked against that run's start.json), the pose
# and TF come from the localizer, and Nav2's velocity goes to the localizer's nav gate (/hive/track/cmd_vel_nav),
# which forwards it to the guard's /hive/cmd_vel_nav only while the track is ok.


def fake_track(folder, tracked="gripper_01", tamper=False):
    """A peer localizer's run folder as peer_localizer._write_maps leaves it (a 4x3 free map)."""
    import hashlib
    folder.mkdir(parents=True, exist_ok=True)
    pgm = b"P5\n4 3\n255\n" + bytes([254] * 12)
    text = json.dumps({"image": "map.pgm", "mode": "trinary", "resolution": 0.05, "origin": [0.0, 0.0, 0.0],
                       "negate": 0, "occupied_thresh": 0.65, "free_thresh": 0.25}) + "\n"
    (folder / "map.pgm").write_bytes(pgm)
    (folder / "map.yaml").write_text(text, encoding="utf-8")
    files = {"map.pgm": hashlib.sha256(pgm).hexdigest(), "map.yaml": hashlib.sha256(text.encode()).hexdigest()}
    start = {"schema": "hive.track-start.v1", "tracked": tracked, "observer": "lidar_01", "at": "dropoff_zone",
             "initial": {"x": 0.55, "y": 0.55, "yaw": 0.0, "evidence": "operator"}, "lease_epoch": 7,
             "since": 1.0, "observer_pose": {"x": 2.6, "y": 1.6, "yaw": 1.5708}, "files": files}
    (folder / "start.json").write_text(json.dumps(start), encoding="utf-8")
    if tamper:
        (folder / "map.pgm").write_bytes(pgm[:-1] + b"\x00")
    return folder


def tracked_refused(root, track, robot="gripper_01"):
    with pytest.raises(nav_params.NavParamsError) as info:
        nav_params.build(root, robot, "laptop", track_dir=track)
    print("REJECTED: " + str(info.value))
    return str(info.value)


@needs_ros_files
def test_a_tracked_body_without_its_peer_localizer_is_refused():
    # nav_up.sh passes --track only while runs/track/<robot>.env names a live localizer
    text = tracked_refused(REPO, None)
    assert "peer localizer" in text and "track_up.sh" in text


@needs_ros_files
def test_a_slam_body_given_a_track_is_refused(tmp_path):
    assert "tracked body" in tracked_refused(REPO, fake_track(tmp_path / "t", "lidar_01"), robot="lidar_01")


@needs_ros_files
@pytest.mark.parametrize("case,why", [
    ("other", "tracks camera_01"),           # another car's localizer run: its map and lease are not this car's
    ("tamper", "changed since"),             # the map was edited after the localizer wrote it
    ("missing", "start.json"),               # not a localizer run folder
])
def test_a_track_folder_that_is_not_this_cars_localizer_run_is_refused(tmp_path, case, why):
    folder = tmp_path / "t"
    if case == "other":
        fake_track(folder, tracked="camera_01")
    elif case == "tamper":
        fake_track(folder, tamper=True)
    else:
        folder.mkdir()
    assert why in tracked_refused(REPO, folder)


@needs_ros_files
@pytest.mark.parametrize("key", ["body.length_m", "body.width_m", "deadband.wheel_start_mps"])
def test_an_unknown_fact_of_the_tracked_body_is_refused(tmp_path, key):
    root = copy_root(tmp_path)
    make_unknown(root, "gripper_01", key)
    text = tracked_refused(root, fake_track(tmp_path / "t"))
    assert key in text and "unknown" in text


@needs_ros_files
def test_a_tracked_body_without_the_tracked_policy_is_refused(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml",
              lambda d: {**d, "perception": {k: v for k, v in d["perception"].items() if k != "navigate_to_tracked"}})
    assert "navigate_to_tracked" in tracked_refused(root, fake_track(tmp_path / "t"))


@pytest.fixture(scope="module")
def tracked(tmp_path_factory):
    if not nav_params.NAV2_BASE.is_file():
        pytest.skip("Nav2 parameter files are not installed")
    folder = fake_track(tmp_path_factory.mktemp("track") / "gripper_01")
    out = tmp_path_factory.mktemp("nav")
    meta, docs = nav_params.build(REPO, "gripper_01", "laptop", track_dir=folder)
    doc = nav_params.write(out, meta, docs)
    return doc, {name: yaml.safe_load((out / name).read_text(encoding="utf-8")) for name in docs}, out, folder


def test_tracked_meta_names_the_localizers_map_lease_and_gate(tracked):
    doc, files, out, folder = tracked
    assert sorted(files) == ["map_server.yaml", "nav2.yaml"]
    assert sorted(p.name for p in out.iterdir()) == ["map_server.yaml", "nav-params.json", "nav2.yaml"]
    assert doc["localization"] == "tracked" and doc["domain_id"] == 44
    assert doc["frames"] == {"map": "map", "odom": "odom", "base": "base_footprint"}
    assert doc["track"]["dir"] == str(folder.resolve()) and doc["track"]["lease_epoch"] == 7
    assert doc["track"]["observer"] == "lidar_01"
    assert doc["cmd_vel_out"] == "/hive/track/cmd_vel_nav" and doc["guard_nav_in"] == "/hive/cmd_vel_nav"
    assert "start_pose" not in doc and "scan_topic" not in doc
    assert doc["inputs"]["body.length_m"] == {"value": 0.2785, "evidence": "inferred"}
    assert files["map_server.yaml"]["map_server"]["ros__parameters"]["yaml_filename"] == \
        str((folder / "map.yaml").resolve())


def test_tracked_nav2_has_no_sensor_and_ends_on_the_localizers_gate(tracked):
    _, files, _, _ = tracked
    nav = files["nav2.yaml"]
    assert "amcl" not in nav and "map_server" not in nav
    for name in ("local_costmap", "global_costmap"):
        cm = nav[name][name]["ros__parameters"]
        assert cm["plugins"] == ["static_layer", "inflation_layer"] and "obstacle_layer" not in cm
        assert cm["static_layer"]["map_subscribe_transient_local"] is True
        assert json.loads(cm["footprint"]) == [[0.13925, 0.0835], [0.13925, -0.0835], [-0.13925, -0.0835], [-0.13925, 0.0835]]
        # no TF until confirm_track: Nav2 must wait for its first tracked TF, not fail its bringup after 60 s
        assert cm["initial_transform_timeout"] >= 600
        assert cm["transform_tolerance"] == nav_params.TRACKED_TRANSFORM_TOLERANCE_S
    cmo = nav["collision_monitor"]["ros__parameters"]
    assert cmo["cmd_vel_out_topic"] == "/hive/track/cmd_vel_nav"
    assert all(cmo[s]["enabled"] is False for s in cmo["observation_sources"])  # no sensor of its own
    text = json.dumps(nav)
    assert '"/hive/cmd_vel_nav"' not in text   # only the localizer's gate writes the guard's nav input
    assert '"cmd_vel"' not in text.replace('"cmd_vel_in_topic"', "").replace('"cmd_vel_out_topic"', "")


def test_tracked_rpp_keeps_the_heading_observable_and_the_bt_has_no_recoveries(tracked):
    doc, files, _, _ = tracked
    nav = files["nav2.yaml"]
    c = nav["controller_server"]["ros__parameters"]
    rpp = c["FollowPath"]
    assert rpp["use_rotate_to_heading"] is False   # no spin in place: the track's heading is seen from motion
    assert rpp["allow_reversing"] is True           # a goal behind is reached backwards, not by driving away
    floor = doc["derived"]["floor_mps"]
    assert rpp["desired_linear_vel"] > floor and rpp["min_approach_linear_velocity"] == floor
    goal = c["general_goal_checker"]
    assert goal["xy_goal_tolerance"] == pytest.approx(0.20 / 2)        # half navigate_to_tracked.arrival_xy_m
    assert goal["yaw_goal_tolerance"] == pytest.approx(3.14159)        # navigate_to_tracked.arrival_yaw_rad
    bt = nav["bt_navigator"]["ros__parameters"]["default_nav_to_pose_bt_xml"]
    xml = Path(bt).read_text(encoding="utf-8")
    assert "RecoveryNode" not in xml and "Spin" not in xml and "BackUp" not in xml


def test_tracked_planner_is_smac_2d_so_reversing_rpp_sees_no_false_cusps(tracked):
    # RPP with allow_reversing cuts its lookahead at the first path cusp (two segments with a negative dot product);
    # NavFn's gradient path wiggles below a cell, so the carrot fell to 0.03-0.22 m and the car pivoted into
    # camera_01's cells (pilot s123): Smac 2D's smoothed A* path has no such wiggles
    _, files, _, _ = tracked
    grid = files["nav2.yaml"]["planner_server"]["ros__parameters"]["GridBased"]
    assert grid["plugin"] == "nav2_smac_planner::SmacPlanner2D"
    assert "use_astar" not in grid                     # no NavFn key left behind
    assert grid["allow_unknown"] is True and grid["tolerance"] == pytest.approx(0.2)
    assert grid["cost_travel_multiplier"] > 0          # the path keeps off inflated cells, not along their edge
    assert grid["use_final_approach_orientation"] is False


def test_tracked_global_inflation_keeps_the_path_off_the_trackers_keep_out(tracked):
    # the tracker drops scan points within track_params.CLEARANCE_M of an occupied cell as the map's; Smac's path
    # passed post_1 with the car's face 0.03-0.06 m outside it, RPP cut the bend's inside ~0.08 m more and the face
    # the observer saw was erased (pilot 14 b2: track lost, LOCALIZATION_INVALID). The global costmap's inflation
    # now reaches past half width + padding + keep-out + that cut, and is soft (cost falls slowly) so Smac pays to
    # keep away; the local costmap (RPP's lethal-only collision check) keeps the ICP body's values
    _, files, _, _ = tracked
    nav = files["nav2.yaml"]
    glob = nav["global_costmap"]["global_costmap"]["ros__parameters"]
    local = nav["local_costmap"]["local_costmap"]["ros__parameters"]
    reach = 0.11 + glob["footprint_padding"] + track_params.CLEARANCE_M + 0.10
    assert glob["inflation_layer"]["inflation_radius"] >= reach
    assert glob["inflation_layer"]["cost_scaling_factor"] <= 3.0
    assert glob["footprint_padding"] == pytest.approx(nav_params.FOOTPRINT_PADDING_M)
    assert local["inflation_layer"]["inflation_radius"] == pytest.approx(nav_params.INFLATION_RADIUS_M)
    assert local["inflation_layer"]["cost_scaling_factor"] == pytest.approx(5.0)


def test_an_icp_body_keeps_its_inflation(built):
    _, files, _ = built
    nav = files["nav2.yaml"]
    for name in ("local_costmap", "global_costmap"):
        inflation = nav[name][name]["ros__parameters"]["inflation_layer"]
        assert inflation["inflation_radius"] == pytest.approx(nav_params.INFLATION_RADIUS_M)
        assert inflation["cost_scaling_factor"] == pytest.approx(5.0)


def test_an_icp_body_keeps_navfn(built):
    _, files, _ = built
    grid = files["nav2.yaml"]["planner_server"]["ros__parameters"]["GridBased"]
    assert grid["plugin"] == "nav2_navfn_planner::NavfnPlanner"


def test_the_cli_builds_the_tracked_car(tmp_path):
    if not nav_params.NAV2_BASE.is_file():
        pytest.skip("Nav2 is not installed")
    folder = fake_track(tmp_path / "t")
    out = tmp_path / "out"
    cmd = [sys.executable, str(NAV_PY), "build", "gripper_01", "--out", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", **LAPTOP})
    assert proc.returncode == 1 and "track_up.sh" in proc.stderr and not out.exists()
    proc = subprocess.run(cmd + ["--track", str(folder)], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", **LAPTOP})
    assert proc.returncode == 0, proc.stderr
    assert "tracked by lidar_01" in proc.stdout


# ---------------------------------------------------------------- B5: the real body (desktop): CAD footprint, own returns


def test_the_laptop_body_is_centred_and_reads_the_raw_scan(built):
    doc, files, _ = built
    assert doc["scan_filter"] is None and doc["scan_topic"] == doc["lidar_topic"]
    fp = doc["derived"]["footprint"]
    assert fp[0][0] == -fp[2][0] and "centred" in doc["derived"]["footprint_source"]


@needs_ros_files
def test_the_desktop_body_gets_its_cad_footprint_and_drops_its_own_returns(monkeypatch, tmp_path):
    """The desktop lidar_01 with a mount (its calibration's): the laptop's resolved inputs stand in for the facts."""
    real_resolve, real_inputs = nav_params._resolve, nav_params.inputs
    monkeypatch.setattr(nav_params, "_resolve", lambda root, rid, profile: real_resolve(root, rid, "laptop"))
    monkeypatch.setattr(nav_params, "inputs",
                        lambda root, rid, profile, resolved=None: real_inputs(root, rid, "laptop", resolved))
    meta, docs = nav_params.build(REPO, "lidar_01", "desktop")
    from hive_agent.calib import lidar as cl
    urdf = REPO / "hive_description" / "urdf" / "hive_lidar_car.urdf"
    box = cl.cad_footprint(urdf.read_text(), meta["inputs"]["body.length_m"]["value"],
                           meta["inputs"]["body.width_m"]["value"])
    sf = meta["scan_filter"]
    assert sf["box"] == box and sf["source"] == "hive_description/urdf/hive_lidar_car.urdf"
    assert sf["in"] == meta["lidar_topic"] == "/scan" and sf["out"] == meta["scan_topic"] == nav_params.BODY_FILTERED_SCAN
    assert sf["mount"] == [meta["mount"]["x"], meta["mount"]["y"], meta["mount"]["yaw"]]
    assert sf["margin_m"] == nav_params.FOOTPRINT_PADDING_M
    assert meta["derived"]["footprint"] == [[box["front_m"], box["left_m"]], [box["front_m"], box["right_m"]],
                                            [box["rear_m"], box["right_m"]], [box["rear_m"], box["left_m"]]]
    nav2 = docs["nav2.yaml"]
    for cm in ("local_costmap", "global_costmap"):
        p = nav2[cm][cm]["ros__parameters"]
        assert p["obstacle_layer"]["scan"]["topic"] == nav_params.BODY_FILTERED_SCAN
        assert json.loads(p["footprint"]) == meta["derived"]["footprint"]
    assert nav2["collision_monitor"]["ros__parameters"]["scan"]["topic"] == nav_params.BODY_FILTERED_SCAN
    assert docs["slam.yaml"]["slam_toolbox"]["ros__parameters"]["scan_topic"] == nav_params.BODY_FILTERED_SCAN
