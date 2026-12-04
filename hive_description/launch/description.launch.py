from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def start_model(context):
    variant = LaunchConfiguration("variant").perform(context)
    share = Path(get_package_share_directory("hive_description"))
    description = (share / "urdf" / f"hive_{variant}_car.urdf").read_text(encoding="utf-8")
    return [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[{
                "robot_description": description,
                "frame_prefix": ParameterValue(LaunchConfiguration("frame_prefix"), value_type=str),
            }],
            namespace=LaunchConfiguration("namespace"),
        ),
        Node(
            package="joint_state_publisher",
            executable="joint_state_publisher",
            parameters=[{"robot_description": description}],
            namespace=LaunchConfiguration("namespace"),
            condition=IfCondition(LaunchConfiguration("preview_joints")),
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("variant", choices=["lidar", "camera", "gripper"]),
        DeclareLaunchArgument("namespace", default_value=""),
        DeclareLaunchArgument("frame_prefix", default_value=""),
        DeclareLaunchArgument("preview_joints", default_value="false"),
        OpaqueFunction(function=start_model),
    ])

