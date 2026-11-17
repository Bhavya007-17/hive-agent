"""Launch the cmd guard of one car (contract G1):

    ros2 launch hive_car_stack cmd_guard.launch.py params:=<guard-params.json>

ROS_DOMAIN_ID must be the car's domain (source scripts/fleet_env.sh <robot_id>); the guard refuses to guess it. On the
agent machine scripts/car_stack_up.sh starts the guards from source instead, one per car.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "params", description="guard params file (contract G2), written by scripts/car_params.py guard <robot_id>"),
        Node(package="hive_car_stack", executable="cmd_guard", arguments=["--params", LaunchConfiguration("params")],
             output="screen"),
    ])
