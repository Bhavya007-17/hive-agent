#!/usr/bin/env python3
"""Phase A6 nav stack parameters of one car, for the agent machine (hive_car_stack/launch/nav_stack.launch.py).

Built from the robot's resolved body (scripts/body.py: on the laptop the emulated overlay fills unknowns, on the
desktop never), its guard caps and deadband floor (scripts/car_params.py) and its start mark in
arena/arena.<profile>.yaml (start_poses.<robot_id>). The stack it parameterises, in the car's ROS domain:

    static TF        base_footprint -> base_link (identity) -> <lidar.frame_id> (the lidar mount)
    icp_odometry     rtabmap 2D ICP on the car's scan: odom -> base_footprint, started at the start mark, so the
                     odom frame (and slam_toolbox's map frame, which starts on it) is the arena frame
    slam_toolbox     online_async, resolution 0.05 m: map -> odom and /map. No AMCL anywhere
    Nav2             navigation_launch (no AMCL, no map_server): Regulated Pure Pursuit with its minimum speeds at
                     the per-wheel floor; collision_monitor's output is the cmd guard's /hive/cmd_vel_nav, never
                     /cmd_vel; the global planner may plan through unknown space (allow_unknown)
    pose publisher   /hive/robot_pose (PoseStamped, map) and /hive/localization_state {ok, epoch, age_s} at 5 Hz

A10, a body with localization tracked (no sensors of its own; docs/TRACKING.md): its peer localizer
(scripts/track_up.sh) publishes its pose, localization state, /odom and TF map -> odom -> base_footprint in its
domain while the track is ok, and nothing while not. Its stack, built from that localizer's run folder (--track):

    map_server       the static map the localizer snapshotted from the observer at track_up (map.yaml, checked
                     against the run's start.json), no SLAM, no ICP, no pose publisher, no lidar TF
    Nav2             the tracked footprint, static-only costmaps (later obstacles are the observer's scan_route's;
                     the global one inflated wide and soft, so the path keeps the faces out of the tracker's keep-out),
                     RPP without rotate-to-heading (a spin in place hides the heading from the track) and with
                     reversing (on Smac 2D's smoothed path: NavFn's sub-cell wiggles read as cusps), goal
                     tolerances from arena perception.navigate_to_tracked, the BT without recoveries;
                     collision_monitor (no source of its own) ends on the localizer's nav gate
                     /hive/track/cmd_vel_nav, which forwards to the guard's /hive/cmd_vel_nav only while ok

    python3 scripts/nav_params.py [--root DIR] build <robot_id> --out DIR [--track RUN]   write the files into DIR
    python3 scripts/nav_params.py [--root DIR] check <robot_id> [--track RUN]   print hive.nav-params.v1, write nothing

Files: nav-params.json (schema hive.nav-params.v1: localization, frames, mount, start pose, footprint, the derived
tuning, every input with its evidence class, the sha256 of every file), icp.yaml, slam.yaml, nav2.yaml, pose.yaml;
for a tracked body nav-params.json (with the localizer run it was built from), nav2.yaml, map_server.yaml.
Refused (exit 1, nothing written) when the body is neither localization slam nor tracked, or a fact the stack needs
is unknown on the profile: the lidar mount, the body footprint, lidar.rate_hz / range_max_m / frame_id, frames.base,
the deadband floor, the wheel base, or the robot's start mark (a tracked body: its footprint, frames.base, the floor,
the wheel base, perception.navigate_to_tracked). A tracked body is refused without --track (its peer localizer is
down) or with the run of another car or a map changed since; --track is refused for a slam body. Unknown never
defaults (rule 8). The profile comes from HIVE_FLEET, else from .env. Exit status: 0 ok, 1 refused, 2 usage.
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import yaml

import arena
import body
import car_params
import fleet
import track_params
from hive_car_stack.peer_localizer import START_SCHEMA as TRACK_START_SCHEMA  # on sys.path via track_params
from hive_agent.calib import lidar as cl  # noqa: E402  (B5: the CAD footprint)

SCHEMA = "hive.nav-params.v1"
NAV2_BASE = Path("/opt/ros/jazzy/share/nav2_bringup/params/nav2_params.yaml")
SLAM_BASE = Path("/opt/ros/jazzy/share/slam_toolbox/config/mapper_params_online_async.yaml")
GUARD_NAV_TOPIC = "/hive/cmd_vel_nav"  # hive_car_stack guard_core.NAV_TOPIC: Nav2's only way to the car
DOCK_CMD_TOPIC = "/hive/nav2_docking_cmd_vel"  # docking_server's cmd_vel, remapped where nothing listens
POSE_TOPIC = "/hive/robot_pose"
STATE_TOPIC = "/hive/localization_state"
POSE_RATE_HZ = 5.0
MAP_FRAME, ODOM_FRAME, BASE_LINK = "map", "odom", "base_link"
# How long a BT action node waits for a server to acknowledge a goal (the base has 20 ms): a loaded laptop missed
# 20 ms on a healthy planner and the BT aborted the goal; the node returns RUNNING while it waits, so a longer wait
# only delays noticing a dead server
BT_SERVER_TIMEOUT_MS = 250
NAV2_NODES = ("bt_navigator", "controller_server", "local_costmap", "global_costmap", "planner_server",
              "smoother_server", "behavior_server", "waypoint_follower", "route_server", "velocity_smoother",
              "collision_monitor", "docking_server")
FILES = ("icp.yaml", "slam.yaml", "nav2.yaml", "pose.yaml")
# Policies of ours (not car facts). The goal tolerances are tighter than navigate_to's verifier (0.2 m / 0.3 rad):
# a pure spin at the floor turns about 0.73 rad/s on the emulated motors and the pose the goal checker sees is
# ~0.17 s old (scan stamped at the start of its revolution + ICP), so the car turns on ~0.19 rad after the checker
# accepts (pose lag + motor coast; collision_monitor's base_shift_correction off): at 0.25 rad the spin stopped
# 0.06-0.07 rad short (3 gotos, emulator truth, 2026-11-22). A car that arrives already heading within the
# tolerance does not spin and stops up to the tolerance off (0.197 rad at 0.25). 0.20 ~ the coast: a spin ends
# near the goal heading, a no-spin arrival 0.2 rad at most, and 0.1 of the verifier's 0.3 rad stays for SLAM.
XY_GOAL_TOLERANCE_M = 0.10
YAW_GOAL_TOLERANCE_RAD = 0.20
CRUISE_FRACTION = 0.8           # RPP desired_linear_vel = this * v_max
SPIN_MARGIN = 1.0               # rotate_to_heading_angular_vel = this * the pure spin at the floor (cap w_max):
                                # the slowest spin the wheels make, so the least yaw passes during the pose's lag
MAX_LASER_RANGE_M = 8.0         # slam_toolbox / costmap marking range, at most the lidar's range_max
POSE_MAX_AGE_PERIODS = 5        # localization ok while the pose is at most this many scan periods old
STOP_DECEL_MPS2 = 5.0           # velocity_smoother max_decel: a ramp from cruise to 0 within one 20 Hz period
STOP_DECEL_RADPS2 = 30.0
INFLATION_RADIUS_M = 0.25
FOOTPRINT_PADDING_M = 0.02
BODY_FILTERED_SCAN = "/hive/scan_body_filtered"  # B5: the lidar's scan less the car's own body (self_filter box)
# A10 tracked body
TRACKED_FILES = ("nav2.yaml", "map_server.yaml")
TRACK_NAV_IN = track_params.TOPICS["nav_in"]      # the localizer's nav gate: Nav2's final velocity goes here
NO_SCAN_TOPIC = "/hive/track/no_scan"            # collision_monitor's disabled source: nothing publishes it
# a tracked body's global planner: Smac 2D's smoothed A* path. RPP with allow_reversing cuts its lookahead at the
# path's first cusp (two segments with a negative dot product); NavFn's gradient path wiggles below a cell, so the
# carrot fell to 0.03-0.22 m, the curvature to 8-50 and the car pivoted into a mapped car (pilot s123, 2026-11-28)
TRACKED_PLANNER = {"plugin": "nav2_smac_planner::SmacPlanner2D", "tolerance": 0.2, "allow_unknown": True,
                   "cost_travel_multiplier": 2.0, "use_final_approach_orientation": False,
                   "max_planning_time": 2.0}
# a tracked body's global costmap inflation: wider and softer than the ICP body's, so Smac keeps the path off the
# map by more than half width + padding + the tracker's keep-out (track_params.CLEARANCE_M: a face inside it is
# dropped as the map's) + RPP's cut on a bend's inside (~0.08 m). Pilot 14 b2 passed post_1 with the face 0.03-0.06 m
# from the keep-out and lost the track; planner probe s140 (2026-11-28): 0.45 / 3.0 keeps the plan 0.39 m off post_1
TRACKED_GLOBAL_INFLATION = {"inflation_radius": 0.45, "cost_scaling_factor": 3.0}
TRACKED_BT = Path("/opt/ros/jazzy/share/nav2_bt_navigator/behavior_trees/navigate_w_replanning_time.xml")
# The costmaps wait at activation for TF map -> base_footprint, which the localizer publishes only once the track is
# confirmed (navigate_to's confirm_track drive): Nav2's lifecycle bringup stays at controller_server until then, up
# to this long (Nav2's 60 s default would fail it first); then nav_down / nav_up.
TRACKED_INITIAL_TF_TIMEOUT_S = 3600.0
# The localizer's TF is stamped at the scan's tick (7.2 Hz, ~0.14 s apart) and Nav2 reads the latest one: the same
# slack as the ICP stack.
TRACKED_TRANSFORM_TOLERANCE_S = 0.5


class NavParamsError(Exception):
    """A nav stack that must not start; the message says what to fix."""


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fact(facts, key, robot_id, need="a finite number", check=_number):
    fact = facts.get(key)
    value = fact.get("value") if isinstance(fact, dict) else None
    if value is None:
        cls = fact.get("evidence") if isinstance(fact, dict) else "absent"
        raise NavParamsError(f"{robot_id}: {key} is unknown (evidence {cls}); the nav stack needs it: measure it "
                             f"into robots/{robot_id}.measured.yaml")
    if not check(value):
        raise NavParamsError(f"{robot_id}: {key} must be {need}, got {value!r}")
    return {"value": value, "evidence": fact["evidence"]}


def _start_pose(root, robot_id, profile):
    path = Path(root) / "arena" / f"arena.{profile}.yaml"
    try:
        data = arena.load_arena(path)
    except arena.ArenaError as exc:
        raise NavParamsError(f"{robot_id}: the start mark is read from {path.name}: {exc}") from exc
    pose = ((data or {}).get("start_poses") or {}).get(robot_id)
    if not (isinstance(pose, dict) and set(pose) == {"x", "y", "yaw"} and all(_number(pose[k]) for k in pose)):
        raise NavParamsError(f"{robot_id}: arena/{path.name} has no start_poses.{robot_id} {{x, y, yaw}} (got "
                             f"{pose!r}); SLAM starts on the car's start mark so that map frame = arena frame")
    return {"x": float(pose["x"]), "y": float(pose["y"]), "yaw": float(pose["yaw"]),
            "source": f"arena/{path.name} start_poses.{robot_id}"}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve(root, robot_id, profile):
    try:
        return (car_params.resolve(root, robot_id, profile),
                body.load(Path(root) / "robots", robot_id, profile))
    except (car_params.CarParamsError, body.BodyError) as exc:
        raise NavParamsError(str(exc)) from exc


def inputs(root, robot_id, profile, resolved=None):
    """(car params, the facts the stack reads with their evidence, start pose). Raises NavParamsError."""
    params, loaded = resolved or _resolve(root, robot_id, profile)
    if params["localization"] != "slam":
        raise NavParamsError(f"{robot_id}: localization.method is {params['localization']!r}; the nav stack is for "
                             "a body with localization slam or tracked")
    for feature in ("base", "lidar"):
        if feature not in params["features"]:
            raise NavParamsError(f"{robot_id}: the nav stack needs a {feature} (features {params['features']})")
    if params["wheel_start_mps"]["value"] is None:
        raise NavParamsError(f"{robot_id}: deadband.wheel_start_mps is unknown; Regulated Pure Pursuit is tuned "
                             "around the floor: run scripts/measure_deadband.py first")
    facts = body.resolved_facts(loaded)
    positive = (lambda v: _number(v) and v > 0)
    text = (lambda v: isinstance(v, str) and bool(v) and "/" not in v)
    got = {
        "lidar.frame_id": _fact(facts, "lidar.frame_id", robot_id, "a frame name", text),
        "lidar.rate_hz": _fact(facts, "lidar.rate_hz", robot_id, "a number > 0", positive),
        "lidar.range_min_m": _fact(facts, "lidar.range_min_m", robot_id),
        "lidar.range_max_m": _fact(facts, "lidar.range_max_m", robot_id, "a number > 0", positive),
        "lidar.mount_x_m": _fact(facts, "lidar.mount_x_m", robot_id),
        "lidar.mount_y_m": _fact(facts, "lidar.mount_y_m", robot_id),
        "lidar.mount_yaw_rad": _fact(facts, "lidar.mount_yaw_rad", robot_id),
        "body.length_m": _fact(facts, "body.length_m", robot_id, "a number > 0", positive),
        "body.width_m": _fact(facts, "body.width_m", robot_id, "a number > 0", positive),
        "frames.base": _fact(facts, "frames.base", robot_id, "a frame name", text),
    }
    if got["frames.base"]["value"] in (MAP_FRAME, ODOM_FRAME, BASE_LINK, got["lidar.frame_id"]["value"]):
        raise NavParamsError(f"{robot_id}: frames.base {got['frames.base']['value']!r} collides with a frame of the "
                             "stack (map, odom, base_link, the lidar frame)")
    return params, got, _start_pose(root, robot_id, profile)


def _track_run(track_dir, robot_id, observer):
    """The peer localizer run a tracked body's stack is built from: its start.json (hive.track-start.v1) names this
    car and its observer, and the map it snapshotted is unchanged. Raises NavParamsError."""
    folder = Path(track_dir).resolve()
    path = folder / "start.json"
    try:
        start = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NavParamsError(f"{robot_id}: {folder} has no start.json, so it is not a peer localizer run "
                             f"(scripts/track_up.sh writes runs/track/<stamp>/{robot_id}/)") from None
    except (OSError, ValueError) as exc:
        raise NavParamsError(f"{robot_id}: {path} is unreadable: {exc}") from exc
    if not isinstance(start, dict) or start.get("schema") != TRACK_START_SCHEMA:
        raise NavParamsError(f"{robot_id}: {path} is not {TRACK_START_SCHEMA}")
    if start.get("tracked") != robot_id:
        raise NavParamsError(f"{robot_id}: {folder} tracks {start.get('tracked')}, not {robot_id}")
    if start.get("observer") != observer:
        raise NavParamsError(f"{robot_id}: {folder} is observed by {start.get('observer')}, but robots/{robot_id}.yaml "
                             f"localization.observer is {observer}")
    epoch = start.get("lease_epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool):
        raise NavParamsError(f"{robot_id}: {path} has no lease_epoch (got {epoch!r})")
    files = start.get("files") if isinstance(start.get("files"), dict) else {}
    for name in ("map.yaml", "map.pgm"):
        want, file = files.get(name), folder / name
        if not isinstance(want, str):
            raise NavParamsError(f"{robot_id}: {path} lists no sha256 of {name}")
        if not file.is_file():
            raise NavParamsError(f"{robot_id}: {file} is missing")
        if _sha(file) != want:
            raise NavParamsError(f"{robot_id}: {file} changed since the peer localizer wrote it (its sha256 is not "
                                 "the one in start.json)")
    return {"dir": str(folder), "observer": observer, "at": start.get("at"), "lease_epoch": epoch,
            "map_yaml": str(folder / "map.yaml"), "start_sha256": _sha(path)}


def tracked_inputs(root, robot_id, profile, resolved, track_dir):
    """(car params, facts with evidence, the localizer run, the arena's navigate_to_tracked) of a tracked body.
    Raises NavParamsError."""
    params, loaded = resolved
    observer = loaded.observer
    if track_dir is None:
        raise NavParamsError(f"{robot_id}: localization tracked by {observer}, and its peer localizer is down: start "
                             f"it with scripts/track_up.sh {robot_id} --observer {observer} --at <location_id> "
                             "--initial X,Y,YAW")
    if "base" not in params["features"]:
        raise NavParamsError(f"{robot_id}: the nav stack needs a base (features {params['features']})")
    if params["wheel_start_mps"]["value"] is None:
        raise NavParamsError(f"{robot_id}: deadband.wheel_start_mps is unknown; Regulated Pure Pursuit is tuned "
                             "around the floor: run scripts/measure_deadband.py first")
    facts = body.resolved_facts(loaded)
    positive = (lambda v: _number(v) and v > 0)
    text = (lambda v: isinstance(v, str) and bool(v) and "/" not in v)
    got = {
        "body.length_m": _fact(facts, "body.length_m", robot_id, "a number > 0", positive),
        "body.width_m": _fact(facts, "body.width_m", robot_id, "a number > 0", positive),
        "frames.base": _fact(facts, "frames.base", robot_id, "a frame name", text),
    }
    if got["frames.base"]["value"] in (MAP_FRAME, ODOM_FRAME):
        raise NavParamsError(f"{robot_id}: frames.base {got['frames.base']['value']!r} collides with a frame of the "
                             "stack (map, odom)")
    run = _track_run(track_dir, robot_id, observer)
    try:
        policy = track_params.policy(root, profile)
    except track_params.TrackParamsError as exc:
        raise NavParamsError(f"{robot_id}: {exc}") from exc
    return params, got, run, policy


def derive_tracked(robot_id, params, got, policy):
    """The tuning numbers of a tracked body's stack (pure but for the refusal)."""
    floor, base = params["wheel_start_mps"]["value"], params["wheel_base_m"]["value"]
    v_max, w_max = params["caps"]["v_max_mps"], params["caps"]["w_max_radps"]
    cruise = CRUISE_FRACTION * v_max
    if cruise <= floor:
        raise NavParamsError(f"{robot_id}: cruise {CRUISE_FRACTION} * v_max_mps {v_max} = {cruise:.4g} is not above "
                             f"the floor {floor}: RPP would have no speed range to regulate in")
    spin_floor = 2 * floor / base
    half_l, half_w = got["body.length_m"]["value"] / 2, got["body.width_m"]["value"] / 2
    return {
        "floor_mps": floor, "wheel_base_m": base, "v_max_mps": v_max, "w_max_radps": w_max,
        "spin_at_floor_radps": round(spin_floor, 4),
        "desired_linear_vel": round(cruise, 4),
        "rotate_to_heading_angular_vel": round(min(w_max, SPIN_MARGIN * spin_floor), 4),
        # Nav2 stops inside half the verifier's bound, so the track's own error (~sigma) stays inside the bound
        "xy_goal_tolerance": round(policy.arrival_xy_m / 2, 4), "yaw_goal_tolerance": policy.arrival_yaw_rad,
        "footprint": [[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]],
    }


def body_box(root, robot_id, profile, got):
    """B5: {box, source} of a real body: its footprint box from the axle midpoint out of the one URDF its body file
    cites (calib.lidar.cad_footprint), on the desktop only (a real lidar sees the car it rides on; the emulated
    body's footprint is centred on the axle midpoint and its lidar sees no body). None otherwise."""
    if profile != "desktop":
        return None
    urdf = cl.cited_urdf(root, robot_id)
    if urdf is None:
        return None
    try:
        box = cl.cad_footprint(urdf.read_text(encoding="utf-8"), got["body.length_m"]["value"],
                               got["body.width_m"]["value"])
    except cl.MountError as exc:
        raise NavParamsError(f"{robot_id}: the footprint from {urdf.name}: {exc}") from exc
    return {"box": box, "source": str(Path(urdf).resolve().relative_to(Path(root).resolve()))}


def derive(params, got, box=None):
    """The tuning numbers of the stack (pure). box: body_box's, else the footprint is centred on the base frame."""
    floor, base = params["wheel_start_mps"]["value"], params["wheel_base_m"]["value"]
    v_max, w_max = params["caps"]["v_max_mps"], params["caps"]["w_max_radps"]
    spin_floor = 2 * floor / base
    half_l, half_w = got["body.length_m"]["value"] / 2, got["body.width_m"]["value"] / 2
    rate = got["lidar.rate_hz"]["value"]
    return {
        "floor_mps": floor, "wheel_base_m": base, "v_max_mps": v_max, "w_max_radps": w_max,
        "spin_at_floor_radps": round(spin_floor, 4),
        "desired_linear_vel": round(max(floor, CRUISE_FRACTION * v_max), 4),
        "rotate_to_heading_angular_vel": round(min(w_max, SPIN_MARGIN * spin_floor), 4),
        "xy_goal_tolerance": XY_GOAL_TOLERANCE_M, "yaw_goal_tolerance": YAW_GOAL_TOLERANCE_RAD,
        "footprint": [[half_l, half_w], [half_l, -half_w], [-half_l, -half_w], [-half_l, half_w]] if box is None
        else [[box["box"]["front_m"], box["box"]["left_m"]], [box["box"]["front_m"], box["box"]["right_m"]],
              [box["box"]["rear_m"], box["box"]["right_m"]], [box["box"]["rear_m"], box["box"]["left_m"]]],
        "footprint_source": "body.length_m x body.width_m centred on the base frame" if box is None
        else f"{box['source']}: the wheels' rear + body.length_m, +- body.width_m / 2 from the axle midpoint",
        "max_laser_range_m": min(got["lidar.range_max_m"]["value"], MAX_LASER_RANGE_M),
        "min_laser_range_m": got["lidar.range_min_m"]["value"],
        "pose_rate_hz": POSE_RATE_HZ,
        "pose_max_age_s": round(POSE_MAX_AGE_PERIODS / rate, 3),
    }


def _icp(base_frame, start, scan_topic):
    return {"icp_odometry": {"ros__parameters": {
        "frame_id": base_frame, "odom_frame_id": ODOM_FRAME, "publish_tf": True, "wait_for_transform": 0.3,
        "initial_pose": f"{start['x']} {start['y']} 0 0 0 {start['yaw']}",
        "Reg/Strategy": "1", "Reg/Force3DoF": "true", "Icp/PointToPlaneMinComplexity": "0.04",
        "Icp/VoxelSize": "0.05", "Icp/MaxCorrespondenceDistance": "0.1", "Icp/PointToPlane": "true",
        "Odom/Strategy": "0"}}, "_remap_scan": scan_topic}


def _slam(base_frame, scan_topic, d, slam_base):
    doc = yaml.safe_load(Path(slam_base).read_text(encoding="utf-8"))
    p = doc["slam_toolbox"]["ros__parameters"]
    for key in ("map_file_name", "map_start_pose", "map_start_at_dock"):
        p.pop(key, None)
    p.update({"odom_frame": ODOM_FRAME, "map_frame": MAP_FRAME, "base_frame": base_frame, "scan_topic": scan_topic,
              "mode": "mapping", "resolution": 0.05, "min_laser_range": d["min_laser_range_m"],
              "max_laser_range": d["max_laser_range_m"], "minimum_time_interval": 0.2, "transform_timeout": 0.3,
              "minimum_travel_distance": 0.1, "minimum_travel_heading": 0.15, "map_update_interval": 1.0,
              "do_loop_closing": True, "scan_buffer_maximum_scan_distance": d["max_laser_range_m"],
              "loop_search_maximum_distance": 3.0, "use_sim_time": False})
    return doc


def _scan_source(topic, d):
    return {"topic": topic, "max_obstacle_height": 2.0, "min_obstacle_height": -1.0, "clearing": True,
            "marking": True, "data_type": "LaserScan", "raytrace_max_range": d["max_laser_range_m"],
            "raytrace_min_range": 0.0, "obstacle_max_range": min(d["max_laser_range_m"], 3.0),
            "obstacle_min_range": 0.0}


def _nav2(base_frame, scan_topic, d, nav2_base):
    doc = yaml.safe_load(Path(nav2_base).read_text(encoding="utf-8"))
    out = {name: doc[name] for name in NAV2_NODES}  # no amcl, map_server, map_saver, loopback_simulator
    footprint = json.dumps(d["footprint"])

    def ros(name):
        section = out[name]
        return section[name]["ros__parameters"] if name in ("local_costmap", "global_costmap") else \
            section["ros__parameters"]

    for name in ("bt_navigator", "behavior_server"):
        ros(name)["robot_base_frame"] = base_frame
    ros("bt_navigator").update({"global_frame": MAP_FRAME, "odom_topic": "/odom",
                                "default_server_timeout": BT_SERVER_TIMEOUT_MS})
    ros("behavior_server").update({"local_frame": ODOM_FRAME, "global_frame": MAP_FRAME, "transform_tolerance": 0.5,
                                   "max_rotational_vel": d["w_max_radps"],
                                   "min_rotational_vel": d["spin_at_floor_radps"]})
    c = ros("controller_server")
    c["controller_frequency"] = 20.0
    c["progress_checker"].update({"required_movement_radius": 0.2, "movement_time_allowance": 15.0})
    c["general_goal_checker"].update({"xy_goal_tolerance": d["xy_goal_tolerance"],
                                      "yaw_goal_tolerance": d["yaw_goal_tolerance"], "stateful": True})
    c["FollowPath"] = {
        "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        "desired_linear_vel": d["desired_linear_vel"], "lookahead_dist": 0.4, "min_lookahead_dist": 0.3,
        "max_lookahead_dist": 0.6, "lookahead_time": 1.5, "transform_tolerance": 0.5,
        "rotate_to_heading_angular_vel": d["rotate_to_heading_angular_vel"],
        "use_velocity_scaled_lookahead_dist": False,
        "min_approach_linear_velocity": d["floor_mps"], "approach_velocity_scaling_dist": 0.4,
        "use_collision_detection": True, "max_allowed_time_to_collision_up_to_carrot": 1.0,
        "use_regulated_linear_velocity_scaling": True, "use_cost_regulated_linear_velocity_scaling": False,
        "regulated_linear_scaling_min_radius": 0.6, "regulated_linear_scaling_min_speed": d["floor_mps"],
        "use_fixed_curvature_lookahead": False, "use_rotate_to_heading": True, "rotate_to_heading_min_angle": 0.6,
        "allow_reversing": False, "max_angular_accel": 3.2, "max_robot_pose_search_dist": 10.0,
        "interpolate_curvature_after_goal": False,
    }
    sensor = scan_topic is not None  # None: a tracked body, the static map only
    for name, frame in (("local_costmap", ODOM_FRAME), ("global_costmap", MAP_FRAME)):
        cm = ros(name)
        cm.pop("robot_radius", None)
        cm.update({"global_frame": frame, "robot_base_frame": base_frame, "footprint": footprint,
                   "footprint_padding": FOOTPRINT_PADDING_M, "resolution": 0.05, "transform_tolerance": 0.5})
        cm["inflation_layer"].update({"inflation_radius": INFLATION_RADIUS_M, "cost_scaling_factor": 5.0})
        if sensor:
            cm["obstacle_layer"] = {"plugin": "nav2_costmap_2d::ObstacleLayer", "enabled": True,
                                    "observation_sources": "scan", "scan": _scan_source(scan_topic, d)}
        else:
            cm.pop("obstacle_layer", None)
            cm["static_layer"] = {"plugin": "nav2_costmap_2d::StaticLayer", "map_subscribe_transient_local": True}
    local = ros("local_costmap")
    local.pop("voxel_layer", None)
    local.update({"plugins": ["obstacle_layer" if sensor else "static_layer", "inflation_layer"], "width": 2,
                  "height": 2, "rolling_window": True})
    ros("global_costmap").update({"plugins": ["static_layer", "obstacle_layer", "inflation_layer"] if sensor else
                                  ["static_layer", "inflation_layer"], "track_unknown_space": True})
    ros("planner_server")["GridBased"].update({"tolerance": 0.2, "allow_unknown": True})
    vs = ros("velocity_smoother")
    vs.update({"feedback": "OPEN_LOOP", "odom_topic": "/odom",
               "max_velocity": [d["v_max_mps"], 0.0, d["w_max_radps"]],
               "min_velocity": [-d["v_max_mps"], 0.0, -d["w_max_radps"]],
               # a stop must be a stop: the guard lifts every non-zero wheel to the floor, so a ramp down at
               # 3.2 rad/s^2 kept the car spinning at the floor for ~0.5 s (0.4-0.56 rad past the goal yaw,
               # 2026-11-21); the decel limit ends a ramp in about one smoother period instead
               "max_accel": [0.8, 0.0, 3.2], "max_decel": [-STOP_DECEL_MPS2, 0.0, -STOP_DECEL_RADPS2]})
    cmo = ros("collision_monitor")
    # base_shift_correction off: with it, every velocity waits for a TF at "now", but the ICP odom TF is ~0.17 s
    # old (scan stamped at the start of its revolution), so each command was held ~0.3 s and passed at 3.5 Hz
    # (2026-11-22): the car turned ~0.24 rad past a stop. The polygons keep their margin for that scan age.
    cmo.update({"base_frame_id": base_frame, "odom_frame_id": ODOM_FRAME, "cmd_vel_out_topic": GUARD_NAV_TOPIC,
                "transform_tolerance": 0.5, "base_shift_correction": False})
    cmo["scan"].update({"topic": scan_topic or NO_SCAN_TOPIC, "min_height": -1.0, "max_height": 2.0})
    ros("docking_server").update({"base_frame": base_frame, "fixed_frame": ODOM_FRAME})
    return out


def _section(out, name):
    return out[name][name]["ros__parameters"] if name in ("local_costmap", "global_costmap") else \
        out[name]["ros__parameters"]


def _nav2_tracked(base_frame, d, nav2_base, bt_xml):
    """Nav2 of a tracked body: _nav2 without a sensor, then the tracked rules (module docstring)."""
    out = _nav2(base_frame, None, d, nav2_base)
    rpp = _section(out, "controller_server")["FollowPath"]
    # no spin in place (the track sees the heading only from motion); a carrot behind is driven to backwards, not
    # by a forward circle away from it (RPP refuses reversing with rotate-to-heading on)
    rpp.update({"use_rotate_to_heading": False, "allow_reversing": True})
    _section(out, "planner_server")["GridBased"] = dict(TRACKED_PLANNER)  # replaces NavFn's keys, not merged
    for name in ("local_costmap", "global_costmap"):
        _section(out, name).update({"initial_transform_timeout": TRACKED_INITIAL_TF_TIMEOUT_S,
                                    "transform_tolerance": TRACKED_TRANSFORM_TOLERANCE_S})
    _section(out, "global_costmap")["inflation_layer"].update(TRACKED_GLOBAL_INFLATION)  # the local one: lethal-only use
    cmo = _section(out, "collision_monitor")
    cmo["cmd_vel_out_topic"] = TRACK_NAV_IN
    for source in cmo["observation_sources"]:
        cmo[source]["enabled"] = False  # no sensor of its own; a disabled source is skipped, not "invalid"
    # replanning at 1 Hz, no recovery tree: a spin or backup recovery would drive where the track cannot follow
    _section(out, "bt_navigator")["default_nav_to_pose_bt_xml"] = str(bt_xml)
    return out


def _build_tracked(root, robot_id, profile, resolved, track_dir, nav2_base, bt_xml):
    params, got, run, policy = tracked_inputs(root, robot_id, profile, resolved, track_dir)
    d = derive_tracked(robot_id, params, got, policy)
    for path, why in ((nav2_base, "install ros-jazzy-navigation2"), (bt_xml, "the tracked BT is Nav2's own")):
        if not Path(path).is_file():
            raise NavParamsError(f"{path} is missing: {why}")
    base_frame = got["frames.base"]["value"]
    docs = {"nav2.yaml": _nav2_tracked(base_frame, d, nav2_base, bt_xml),
            "map_server.yaml": {"map_server": {"ros__parameters": {
                "yaml_filename": run["map_yaml"], "topic_name": "map", "frame_id": MAP_FRAME}}}}
    meta = {
        "schema": SCHEMA, "robot_id": robot_id, "profile": profile, "domain_id": params["domain_id"],
        "localization": "tracked", "frames": {"map": MAP_FRAME, "odom": ODOM_FRAME, "base": base_frame},
        "cmd_vel_out": TRACK_NAV_IN, "guard_nav_in": GUARD_NAV_TOPIC, "dock_cmd_vel": DOCK_CMD_TOPIC,
        "track": run, "workspace": params["workspace"], "derived": d, "policy": policy.model_dump(),
        "inputs": {**got, "deadband.wheel_start_mps": params["wheel_start_mps"],
                   "drive.wheel_base_m": params["wheel_base_m"]},
        "bases": {"nav2": {"path": str(nav2_base), "sha256": _sha(nav2_base)},
                  "bt": {"path": str(bt_xml), "sha256": _sha(bt_xml)}},
    }
    return meta, docs


def _pose(robot_id, profile, base_frame, d, root):
    return {"hive_pose_publisher": {"ros__parameters": {
        "robot_id": robot_id, "map_frame": MAP_FRAME, "base_frame": base_frame, "rate_hz": d["pose_rate_hz"],
        "max_age_s": d["pose_max_age_s"], "pose_topic": POSE_TOPIC, "state_topic": STATE_TOPIC,
        "epoch_file": str(Path(root).resolve() / "runs" / "nav" / profile / robot_id / "epoch")}}}


def build(root, robot_id, profile, nav2_base=NAV2_BASE, slam_base=SLAM_BASE, track_dir=None, bt_xml=TRACKED_BT):
    """(the hive.nav-params.v1 document, {file name: YAML document}). track_dir: the peer localizer run of a
    tracked body (runs/track/<stamp>/<robot_id>). Raises NavParamsError."""
    resolved = _resolve(root, robot_id, profile)
    localization = resolved[0]["localization"]
    if localization == "tracked":
        return _build_tracked(root, robot_id, profile, resolved, track_dir, nav2_base, bt_xml)
    if track_dir is not None:
        raise NavParamsError(f"{robot_id}: localization.method is {localization!r}; a peer localizer run (--track) "
                             "is for a tracked body")
    params, got, start = inputs(root, robot_id, profile, resolved)
    box = body_box(root, robot_id, profile, got)
    d = derive(params, got, box)
    base_frame, laser = got["frames.base"]["value"], got["lidar.frame_id"]["value"]
    lidar_topic = params["topics"]["lidar"]
    scan = lidar_topic if box is None else BODY_FILTERED_SCAN
    for path in (nav2_base, slam_base):
        if not Path(path).is_file():
            raise NavParamsError(f"{path} is missing: install ros-jazzy-navigation2 / ros-jazzy-slam-toolbox")
    icp = _icp(base_frame, start, scan)
    icp.pop("_remap_scan")
    docs = {"icp.yaml": icp, "slam.yaml": _slam(base_frame, scan, d, slam_base),
            "nav2.yaml": _nav2(base_frame, scan, d, nav2_base), "pose.yaml": _pose(robot_id, profile, base_frame, d, root)}
    meta = {
        "schema": SCHEMA, "robot_id": robot_id, "profile": profile, "domain_id": params["domain_id"],
        "localization": "slam",
        "frames": {"map": MAP_FRAME, "odom": ODOM_FRAME, "base": base_frame, "base_link": BASE_LINK, "laser": laser},
        "scan_topic": scan, "lidar_topic": lidar_topic, "cmd_vel_out": GUARD_NAV_TOPIC,
        "dock_cmd_vel": DOCK_CMD_TOPIC,
        "scan_filter": None if box is None else {
            "in": lidar_topic, "out": BODY_FILTERED_SCAN, "box": box["box"], "source": box["source"],
            "margin_m": FOOTPRINT_PADDING_M,
            "mount": [got["lidar.mount_x_m"]["value"], got["lidar.mount_y_m"]["value"],
                      got["lidar.mount_yaw_rad"]["value"]]},
        "mount": {"x": got["lidar.mount_x_m"]["value"], "y": got["lidar.mount_y_m"]["value"],
                  "yaw": got["lidar.mount_yaw_rad"]["value"]},
        "start_pose": start, "workspace": params["workspace"], "derived": d,
        "inputs": {**got, "deadband.wheel_start_mps": params["wheel_start_mps"],
                   "drive.wheel_base_m": params["wheel_base_m"]},
        "bases": {"nav2": {"path": str(nav2_base), "sha256": _sha(nav2_base)},
                  "slam": {"path": str(slam_base), "sha256": _sha(slam_base)}},
    }
    return meta, docs


def write(out, meta, docs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shas = {}
    for name in sorted(docs):
        text = yaml.safe_dump(docs[name], sort_keys=True, default_flow_style=None, width=120)
        (out / name).write_text(text, encoding="utf-8")
        shas[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    doc = {**meta, "files": shas}
    (out / "nav-params.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def _parser():
    parser = argparse.ArgumentParser(prog="nav_params.py", description="HIVE Phase A6 nav stack parameters.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the nav stack's parameter files")
    b.add_argument("robot_id")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check", help="print hive.nav-params.v1, write nothing")
    c.add_argument("robot_id")
    for p in (b, c):
        p.add_argument("--track", help="a tracked body's peer localizer run (runs/track/<stamp>/<robot_id>)")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        meta, docs = build(root, args.robot_id, profile, track_dir=args.track)
        if args.command == "check":
            print(json.dumps(meta, indent=2))
            return 0
        doc = write(args.out, meta, docs)
    except (fleet.FleetError, NavParamsError) as exc:
        print(f"nav_params.py: REFUSED: {exc}", file=sys.stderr)
        return 1
    if doc["localization"] == "tracked":
        t = doc["track"]
        print(f"nav_params.py: {args.robot_id} ({profile}): wrote {', '.join(sorted(docs))} and nav-params.json to "
              f"{args.out}; tracked by {t['observer']} (map {t['map_yaml']}, lease epoch {t['lease_epoch']})")
        return 0
    print(f"nav_params.py: {args.robot_id} ({profile}): wrote {', '.join(FILES)} and nav-params.json to {args.out}; "
          f"start {doc['start_pose']['x']:g} {doc['start_pose']['y']:g} {doc['start_pose']['yaw']:g} "
          f"({doc['start_pose']['source']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
