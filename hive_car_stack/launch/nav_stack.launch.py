"""The A6 nav stack of one car, on the agent machine, in the car's ROS domain (the caller sets ROS_DOMAIN_ID).

    ros2 launch hive_car_stack/launch/nav_stack.launch.py params_dir:=<DIR of scripts/nav_params.py build>
                                                          python:=<the venv's python, for the pose publisher>

Everything comes from DIR (nav-params.json and its files), nothing from literals here:
  - static TF <base> -> base_link (identity) and base_link -> <laser> (the lidar mount of the body)
  - rtabmap_odom icp_odometry on the car's scan: odom -> <base>, /odom (2D, started on the start mark)
  - slam_toolbox online_async (lifecycle, autostarted): map -> odom, /map; no AMCL anywhere
  - nav2_bringup navigation_launch.py (no AMCL, no map_server) with nav2.yaml: collision_monitor publishes the
    final velocity on the cmd guard's /hive/cmd_vel_nav; docking_server's own cmd_vel (navigation_launch leaves it
    unremapped) is remapped node-scoped to a topic nothing subscribes, so nothing of Nav2 publishes /cmd_vel
  - hive_car_stack.pose_publisher from this source tree: /hive/robot_pose, /hive/localization_state

A10, nav-params.json localization "tracked" (a body without sensors; docs/TRACKING.md): no static TF, no ICP, no
SLAM, no pose publisher (the peer localizer publishes the pose, the state, /odom and TF map -> odom -> base). Only:
  - nav2_map_server with map_server.yaml (the localizer's snapshot of the observer's map) and its own lifecycle
    manager (lifecycle_manager_map, autostart): /map, transient local
  - the same navigation_launch with nav2.yaml (static-only costmaps, collision_monitor out on the localizer's nav
    gate) and the same docking_server remap
"""
import json
import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription, \
    OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetRemap

PACKAGE_SOURCE = Path(__file__).resolve().parents[1]  # hive_car_stack/ (the python package lives below it)


def _navigation(folder, meta):
    nav_launch = Path(get_package_share_directory("nav2_bringup")) / "launch" / "navigation_launch.py"
    return GroupAction([
        SetRemap(src="docking_server:cmd_vel", dst=meta["dock_cmd_vel"]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(nav_launch)), launch_arguments={
            "params_file": str(folder / "nav2.yaml"), "use_sim_time": "false", "autostart": "true",
            "use_composition": "False", "use_respawn": "False"}.items()),
    ])


def _tracked(folder, meta):
    return [
        Node(package="nav2_map_server", executable="map_server", name="map_server", output="screen",
             parameters=[str(folder / "map_server.yaml")]),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_map",
             output="screen", parameters=[{"autostart": True, "node_names": ["map_server"]}]),
        _navigation(folder, meta),
    ]


def _stack(context):
    folder = Path(LaunchConfiguration("params_dir").perform(context)).resolve()
    python = LaunchConfiguration("python").perform(context)
    meta = json.loads((folder / "nav-params.json").read_text(encoding="utf-8"))
    if meta.get("localization") == "tracked":
        return _tracked(folder, meta)
    frames, mount = meta["frames"], meta["mount"]
    slam_launch = Path(get_package_share_directory("slam_toolbox")) / "launch" / "online_async_launch.py"
    env = {"PYTHONPATH": os.pathsep.join(filter(None, [str(PACKAGE_SOURCE), str(PACKAGE_SOURCE.parent / "hive_agent"),
                                                      os.environ.get("PYTHONPATH", "")]))}
    sf = meta.get("scan_filter")
    body_filter = [] if not sf else [ExecuteProcess(  # B5: the scan less the car's own body, for every node below
        cmd=[python, "-m", "hive_car_stack.self_filter", "--in", sf["in"], "--out", sf["out"], "box",
             "--mount", *[repr(float(v)) for v in sf["mount"]],
             "--box", *[repr(float(sf["box"][k])) for k in ("rear_m", "front_m", "right_m", "left_m")],
             "--margin", repr(float(sf["margin_m"]))], name="hive_self_filter", output="screen", additional_env=env)]
    return body_filter + [
        Node(package="tf2_ros", executable="static_transform_publisher", name="hive_tf_base_link", output="screen",
             arguments=["--frame-id", frames["base"], "--child-frame-id", frames["base_link"]]),
        Node(package="tf2_ros", executable="static_transform_publisher", name="hive_tf_laser", output="screen",
             arguments=["--x", repr(float(mount["x"])), "--y", repr(float(mount["y"])),
                        "--yaw", repr(float(mount["yaw"])),
                        "--frame-id", frames["base_link"], "--child-frame-id", frames["laser"]]),
        Node(package="rtabmap_odom", executable="icp_odometry", name="icp_odometry", output="screen",
             parameters=[str(folder / "icp.yaml")], remappings=[("scan", meta["scan_topic"]), ("odom", "/odom")]),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(slam_launch)), launch_arguments={
            "slam_params_file": str(folder / "slam.yaml"), "use_sim_time": "false", "autostart": "true",
            "use_lifecycle_manager": "false"}.items()),
        _navigation(folder, meta),
        ExecuteProcess(cmd=[python, "-m", "hive_car_stack.pose_publisher", "--ros-args", "--params-file",
                            str(folder / "pose.yaml")], name="hive_pose_publisher", output="screen",
                       additional_env=env),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("params_dir", description="the directory scripts/nav_params.py build wrote"),
        DeclareLaunchArgument("python", default_value=sys.executable,
                              description="the python that runs hive_car_stack.pose_publisher"),
        OpaqueFunction(function=_stack),
    ])
