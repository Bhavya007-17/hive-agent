"""A hand-built emulator config (COMMON contract 1) for the world tests.

Independent of the other workers' files: the arena is COMMON contract 3 verbatim and the facts are the
keys of contract 2 with the values of TASK_sim.md section 4. Evidence classes follow what the robot
files declare; every emulated value is labelled ASSUMED.
"""
import math

MOTOR_COMMANDS = "lid-bot-ws:src/esp_bridge/esp_bridge/motor_commands.py"
SAME_BRIDGE = "same drive bridge as lidar_01 (plan A0E: 'DRIVE (all three cars)')"

# (pwm_start, pwm_dead, top_speed_mps, left_gain, right_gain, motor_time_constant_s,
#  length_m, width_m, height_m, color_rgb), all emulated
EMULATED_DRIVE = {
    "camera_01": (62, 38, 0.46, 0.97, 1.0, 0.15, 0.26, 0.22, 0.11, [60, 60, 65]),
    "lidar_01": (60, 40, 0.45, 1.0, 0.98, 0.15, 0.26, 0.22, 0.14, [50, 55, 90]),
    "gripper_01": (58, 36, 0.44, 1.0, 0.97, 0.18, 0.26, 0.22, 0.11, [90, 50, 50]),
}


def declared(value, source):
    return {"value": value, "evidence": "declared", "source": source, "note": None}


def inferred(value, note):
    return {"value": value, "evidence": "inferred", "source": None, "note": note}


def emulated(value):
    return {"value": value, "evidence": "emulated", "source": None, "note": "ASSUMED: sample value for the world tests"}


def _drive_facts(car_id):
    if car_id == "lidar_01":
        bridge = {
            "drive.bridge_node": declared("motor_commands", f"{MOTOR_COMMANDS}:13"),
            "drive.cmd_topic": declared("/cmd_vel", f"{MOTOR_COMMANDS}:16-21"),
            "drive.cmd_type": declared("geometry_msgs/msg/Twist", f"{MOTOR_COMMANDS}:16-21"),
            "drive.cmd_qos_depth": declared(10, f"{MOTOR_COMMANDS}:16-21"),
            "drive.debug_topics": declared(["/ros_data", "/esp_data"], f"{MOTOR_COMMANDS}:23-24"),
            "drive.wheel_base_m": declared(0.2032, f"{MOTOR_COMMANDS}:32"),
            "drive.pwm_full_scale_mps": declared(0.5, f"{MOTOR_COMMANDS}:48"),
            "drive.pwm_max": declared(255, f"{MOTOR_COMMANDS}:48"),
            "drive.holds_last_command": declared(True, "lid-bot-ws:src/motor_logic/motor_logic.ino:42-57"),
        }
    else:
        app_line = "29" if car_id == "camera_01" else "55"
        bridge = {
            "drive.cmd_topic": declared("/cmd_vel", f"hive:src/App.jsx:{app_line}"),
            "drive.cmd_type": declared("geometry_msgs/msg/Twist", f"hive:src/App.jsx:{app_line}"),
            "drive.debug_topics": emulated([]),
            **{
                key: inferred(value, SAME_BRIDGE)
                for key, value in (
                    ("drive.bridge_node", "motor_commands"),
                    ("drive.cmd_qos_depth", 10),
                    ("drive.wheel_base_m", 0.2032),
                    ("drive.pwm_full_scale_mps", 0.5),
                    ("drive.pwm_max", 255),
                    ("drive.holds_last_command", True),
                )
            },
        }
    keys = (
        "drive.pwm_start", "drive.pwm_dead", "drive.top_speed_mps", "drive.left_gain", "drive.right_gain",
        "drive.motor_time_constant_s", "body.length_m", "body.width_m", "body.height_m", "body.color_rgb",
    )
    return {**bridge, **{key: emulated(value) for key, value in zip(keys, EMULATED_DRIVE[car_id])}}


def _lidar_facts():
    cpp = "sllidar_ros2:src/sllidar_node.cpp"
    launch = "sllidar_ros2:launch/view_sllidar_a1_launch.py"
    return {
        "lidar.topic": declared("/scan", f"{cpp}:62"),
        "lidar.type": declared("sensor_msgs/msg/LaserScan", f"{cpp}:62"),
        "lidar.qos_depth": declared(10, f"{cpp}:62"),
        "lidar.node": declared("sllidar_node", f"{launch}:66"),
        "lidar.frame_id": declared("laser", f"{launch}:17"),
        "lidar.services": declared(["/start_motor", "/stop_motor"], f"{cpp}:303-306"),
        "lidar.invalid_is_inf": declared(True, f"{cpp}:246-247"),
        "lidar.beams": inferred(360, "360 * angle_compensate_multiple (1)"),
        "lidar.angle_min_rad": inferred(-math.pi, "angle_min 0 deg in the message"),
        "lidar.angle_max_rad": inferred(math.pi, "angle_max 360 deg in the message"),
        "lidar.range_min_m": inferred(0.15, "plan A0E: 0.15-12 m"),
        "lidar.range_max_m": inferred(12.0, "plan A0E: 0.15-12 m"),
        "lidar.intensity_valid": inferred(47.0, "usual A1 quality >> 2"),
        **{
            key: emulated(value)
            for key, value in (
                ("lidar.rate_hz", 7.2),
                ("lidar.sample_rate_hz", 2000.0),
                ("lidar.min_detect_m", 0.15),
                ("lidar.noise_sigma_m", 0.015),
                ("lidar.dropout_prob", 0.01),
                ("lidar.mount_x_m", 0.0),
                ("lidar.mount_y_m", 0.0),
                ("lidar.mount_yaw_rad", math.pi),
            )
        },
    }


def _camera_facts():
    return {
        "camera.topic": declared("/camera/raw", "hive:src/App.jsx:30"),
        "camera.type": declared("sensor_msgs/msg/Image", "hive:src/App.jsx:30"),
        **{
            key: emulated(value)
            for key, value in (
                ("camera.node", "camera_node"),
                ("camera.frame_id", "camera"),
                ("camera.qos_depth", 10),
                ("camera.width", 640),
                ("camera.height", 480),
                ("camera.encoding", "rgb8"),
                ("camera.rate_hz", 5.0),
                ("camera.hfov_deg", 69.0),
                ("camera.mount_x_m", 0.10),
                ("camera.mount_z_m", 0.12),
                ("camera.pitch_down_deg", 12.0),
                ("camera.noise_sigma", 2.0),
            )
        },
    }


def _gripper_facts():
    return {
        "gripper.topic": declared("/gripper_open", "hive:backend/server.py:32-33"),
        "gripper.type": declared("std_msgs/msg/Bool", "hive:backend/server.py:32-33"),
        "gripper.open_value": declared(True, "hive:backend/server.py:32-33"),
        **{
            key: emulated(value)
            for key, value in (
                ("gripper.node", "gripper_node"),
                ("gripper.qos_depth", 10),
                ("gripper.starts_open", True),
                ("gripper.actuation_s", 0.4),
                ("gripper.jaw_x_min_m", 0.13),
                ("gripper.jaw_x_max_m", 0.21),
                ("gripper.jaw_half_width_m", 0.045),
            )
        },
    }


def sample_arena():
    """COMMON contract 3, the laptop arena."""
    return {
        "schema": "hive.arena.v1",
        "profile": "laptop",
        "evidence": "emulated",
        "frame": {"name": "arena", "origin": "south-west corner", "x": "east", "y": "north", "units": "m",
                  "angles": "rad"},
        "boundary": {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0, "wall_height_m": 0.30},
        "surfaces": {"floor_rgb": [120, 120, 118], "background_rgb": [200, 205, 210], "wall_rgb": [235, 235, 230],
                     "obstacle_rgb": [150, 110, 70]},
        "colors": {"red": [215, 30, 35], "green": [40, 170, 70], "blue": [35, 70, 210], "yellow": [235, 205, 40]},
        "walls": [{"id": "divider", "from": [1.2, 2.1], "to": [1.2, 3.0], "thickness_m": 0.04, "height_m": 0.30}],
        "obstacles": [
            {"id": "crate_1", "shape": "box", "center": [2.6, 2.05], "size": [0.30, 0.20], "yaw": 0.0,
             "height_m": 0.25},
            {"id": "post_1", "shape": "cylinder", "center": [2.4, 1.0], "radius_m": 0.06, "height_m": 0.30},
        ],
        "blocks": [{"id": "red_block_1", "label": "red_block", "color": "red", "center": [3.4, 2.4], "yaw": 0.0,
                    "size_m": 0.05, "mass_kg": 0.10}],
        "zones": [
            {"id": "dropoff_zone", "rect": [0.2, 0.2, 0.9, 0.9]},
            {"id": "lidar_post", "rect": [0.2, 1.2, 0.9, 1.8]},
            {"id": "camera_post", "rect": [1.5, 2.2, 2.1, 2.8]},
            {"id": "pickup_zone", "rect": [3.0, 2.0, 3.8, 2.8]},
            {"id": "work_area", "rect": [2.4, 1.4, 3.9, 2.9]},
        ],
        "routes": [{"id": "pickup_corridor", "from": "dropoff_zone", "to": "pickup_zone",
                    "waypoints": [[0.55, 0.55], [3.4, 0.55], [3.4, 2.2]]}],
        "start_poses": {
            "camera_01": {"x": 1.8, "y": 2.5, "yaw": 0.0},
            "lidar_01": {"x": 0.55, "y": 1.5, "yaw": 0.0},
            "gripper_01": {"x": 0.55, "y": 0.55, "yaw": 0.0},
        },
    }


def sample_config():
    """A fresh config dict: three cars (domains 91 / 92 / 93), control domain 99, the laptop arena."""
    cars = [
        ("camera_01", 91, {**_drive_facts("camera_01"), **_camera_facts()}),
        ("lidar_01", 92, {**_drive_facts("lidar_01"), **_lidar_facts()}),
        ("gripper_01", 93, {**_drive_facts("gripper_01"), **_gripper_facts()}),
    ]
    return {
        "schema": "hive.emulator-config.v1",
        "profile": "laptop",
        "control_domain_id": 99,
        "arena": sample_arena(),
        "cars": [
            {"id": car_id, "domain_id": domain, "rosbridge_port": 9000 + domain, "facts": facts}
            for car_id, domain, facts in cars
        ],
    }
