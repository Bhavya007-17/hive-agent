"""The ROS side of one emulated car (docs/EMULATED_INTERFACE.md): its nodes, in the car's own context.

Names, types and QoS depths come from the car's facts. Topics and services are absolute, without namespace,
with default QoS (reliable, volatile) at the fact's depth. Only the real car's interface is served: no
odometry, no encoders, no tf, no status topic of our own. Everything here is emulated.

- bridge (drive.bridge_node): the cmd_vel -> serial bridge of motor_commands.py; a non-finite command kills
  it (subscription and debug publishers destroyed, the ESP keeps the last line) until a reset;
- lidar (lidar.node), camera (camera.node), gripper (gripper.node): only for a car whose <sensor>.topic is set;
  the camera node also publishes the depth and its camera_info (B2) when depth.topic is set.

After start, every change to a car's nodes (reset, the manual_publisher node) runs as a task in the car's
own executor, so a car's nodes are only ever touched by that executor's thread.
"""
from __future__ import annotations

import array
import collections
import itertools
import os
import threading
from dataclasses import fields

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import Log
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Empty

from hive_car_emulator.camera import CameraParams, CameraPose, black_frame, depth_mm, render_with_depth
from hive_car_emulator.drive import twist_to_serial
from hive_car_emulator.lidar import LidarParams, simulate_scan
from hive_car_emulator.world import ConfigError

TYPES = {
    "drive.cmd_type": "geometry_msgs/msg/Twist",
    "lidar.type": "sensor_msgs/msg/LaserScan",
    "camera.type": "sensor_msgs/msg/Image",
    "depth.type": "sensor_msgs/msg/Image",
    "gripper.type": "std_msgs/msg/Bool",
}
DEBUG_TOPIC_KINDS = ("ros_data", "esp_data")
MOTOR_SERVICE_KINDS = ("stop_motor", "start_motor")
MANUAL_NODE_PREFIX = "_ros2cli_"  # what `ros2 topic pub` names its node (ros2cli NODE_NAME_PREFIX + "_<pid>")
MANUAL_TWIST_DELAY_S = 1.0
_MANUAL_SERIAL = itertools.count(1)


ROSOUT_TOPIC = "/rosout"
# rcl_qos_profile_rosout_default (rcl/logging_rosout.h); rclpy does not export it.
ROSOUT_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1000, reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL, lifespan=Duration(seconds=10))


def sim_time(world) -> float:
    return world.truth()["t"]


def _car_node(name: str, context):
    """A node of one car that carries its own /rosout publisher, as a node in a process of its own does.

    rcl keeps one rosout publisher per logger name for the whole process. With every car in this one
    process, only the first node of a name (each car's bridge has the same one) would get a publisher, and
    the log lines of the others would leave through it, in the wrong car's domain. So rcl's rosout is off
    for these nodes and each gets a publisher with the rosout QoS. Nothing is published on it: what the
    emulator logs goes to its own console, never to a car's topic.
    """
    node = rclpy.create_node(name, context=context, enable_rosout=False)
    node.create_publisher(Log, ROSOUT_TOPIC, ROSOUT_QOS)
    return node


def _outbound_drop(faults, car: str, now: float) -> bool:
    fault = faults.active("link_drop", car, now)
    return fault is not None and fault.detail("outbound")


class _Facts:
    """Checked reads of one car's facts; ConfigError names the car and the key."""

    def __init__(self, world, car: str):
        self.world, self.car = world, car

    def value(self, key: str):
        return self.world.fact(self.car, key)

    def _refuse(self, key: str, need: str):
        raise ConfigError(f"car {self.car!r}: fact {key!r} must be {need}, got {self.value(key)!r}")

    def name(self, key: str) -> str:
        value = self.value(key)
        if not (isinstance(value, str) and value.startswith("/") and len(value) > 1):
            self._refuse(key, "an absolute ROS name (starting with '/')")
        return value

    def names(self, key: str) -> list:
        value = self.value(key)
        if not (isinstance(value, list) and all(isinstance(v, str) and v.startswith("/") for v in value)
                and len(set(value)) == len(value)):
            self._refuse(key, "a list of distinct absolute ROS names")
        return value

    def text(self, key: str) -> str:
        value = self.value(key)
        if not (isinstance(value, str) and value):
            self._refuse(key, "a non-empty string")
        return value

    def depth(self, key: str) -> int:
        value = self.value(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            self._refuse(key, "an integer >= 1 (QoS history depth)")
        return value

    def rate(self, key: str) -> float:
        value = self.value(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float("inf"):
            self._refuse(key, "a finite number > 0 (Hz)")
        return float(value)

    def check_type(self, key: str) -> None:
        if self.value(key) != TYPES[key]:
            raise ConfigError(f"car {self.car!r}: fact {key!r} is {self.value(key)!r}; this emulator serves only "
                              f"{TYPES[key]!r} there")

    def by_kind(self, key: str, kinds) -> dict:
        """{kind: name} for names whose last path element is one of `kinds`; any other name is refused."""
        named = {}
        for name in self.names(key):
            kind = name.rsplit("/", 1)[-1]
            if kind not in kinds or kind in named:
                raise ConfigError(f"car {self.car!r}: fact {key!r} names {name!r}; this emulator knows what to do "
                                  f"only with one name ending in each of {', '.join(kinds)}")
            named[kind] = name
        return named

    def params(self, cls, group: str):
        return cls.from_facts({f"{group}.{f.name}": self.value(f"{group}.{f.name}") for f in fields(cls)})


class _Bridge:
    """drive.bridge_node: /cmd_vel -> twist_to_serial -> the ESP (World.apply_serial), as motor_commands.py."""

    def __init__(self, world, faults, car: str, context):
        facts = _Facts(world, car)
        facts.check_type("drive.cmd_type")
        self._world, self._faults, self._car = world, faults, car
        self.cmd_topic, self.depth = facts.name("drive.cmd_topic"), facts.depth("drive.cmd_qos_depth")
        self._arithmetic = tuple(facts.value(k) for k in ("drive.wheel_base_m", "drive.pwm_full_scale_mps",
                                                          "drive.pwm_max"))
        self._debug = facts.by_kind("drive.debug_topics", DEBUG_TOPIC_KINDS)
        self.node = _car_node(facts.text("drive.bridge_node"), context)
        self._lock = threading.Lock()
        self._alive, self._commands = False, 0
        self._replies = collections.deque()  # ESP replies not yet read back, oldest first
        self._entities = ()
        self._connect()

    def _connect(self) -> None:
        subscription = self.node.create_subscription(Twist, self.cmd_topic, self._on_command, self.depth)
        self._publishers = {kind: self.node.create_publisher(String, topic, self.depth)
                            for kind, topic in self._debug.items()}
        self._entities = (subscription,)
        with self._lock:
            self._alive = True

    def _on_command(self, message) -> None:
        if self._faults.active("link_drop", self._car, sim_time(self._world)):
            return
        try:
            command = twist_to_serial(message.linear.x, message.angular.z, *self._arithmetic)
        except (ValueError, OverflowError) as exc:
            self._die(message, exc)
            return
        reply = self._world.apply_serial(self._car, command.line)
        with self._lock:
            self._commands += 1
        if "ros_data" in self._publishers:
            self._publishers["ros_data"].publish(String(data=command.line))
        if "esp_data" in self._publishers:
            if self._replies:
                self._publishers["esp_data"].publish(String(data=self._replies.popleft()))
            self._replies.append(reply)

    def _die(self, message, exc: Exception) -> None:
        for subscription in self._entities:
            self.node.destroy_subscription(subscription)
        for publisher in self._publishers.values():
            self.node.destroy_publisher(publisher)
        self._entities, self._publishers = (), {}
        with self._lock:
            self._alive = False
        self.node.get_logger().error(
            f"emulated bridge of {self._car} died like motor_commands.py:48-49: int() raised {type(exc).__name__} "
            f"for linear.x={message.linear.x!r} angular.z={message.angular.z!r}; {self.cmd_topic} subscriber and "
            "debug publishers gone, the car keeps its last command until a reset")

    def reset(self) -> None:
        """Back to power-up: a dead bridge comes back, no replies waiting, command count 0 (executor thread)."""
        if not self._alive:
            self._connect()
        self._replies.clear()
        with self._lock:
            self._commands = 0

    def state(self) -> dict:
        with self._lock:
            return {"alive": self._alive, "commands": self._commands}

    def served(self) -> list:
        return [f"sub:{self.cmd_topic}"] + [f"pub:{topic}" for topic in self._debug.values()]


class _Lidar:
    """lidar.node: emulated LaserScan at lidar.rate_hz, and the motor services of sllidar_node."""

    def __init__(self, world, faults, car: str, context, rng):
        facts = _Facts(world, car)
        facts.check_type("lidar.type")
        self._world, self._faults, self._car, self._rng = world, faults, car, rng
        self._params = facts.params(LidarParams, "lidar")
        self.topic, self._frame = facts.name("lidar.topic"), facts.text("lidar.frame_id")
        self._services = facts.by_kind("lidar.services", MOTOR_SERVICE_KINDS)
        self.node = _car_node(facts.text("lidar.node"), context)
        self._publisher = self.node.create_publisher(LaserScan, self.topic, facts.depth("lidar.qos_depth"))
        for kind, name in self._services.items():
            self.node.create_service(Empty, name, self._on_stop if kind == "stop_motor" else self._on_start)
        self.motor_on = True
        self.node.create_timer(1.0 / facts.rate("lidar.rate_hz"), self._tick)

    def _on_stop(self, _request, response):
        self.motor_on = False
        return response

    def _on_start(self, _request, response):
        self.motor_on = True
        return response

    def _tick(self) -> None:
        now = sim_time(self._world)
        if not self.motor_on or self._faults.active("scan_stale", self._car, now) or \
                _outbound_drop(self._faults, self._car, now):
            return
        scan = simulate_scan(self._world.scene().without(self._car), self._world.lidar_pose(self._car),
                             self._params, self._rng)
        message = LaserScan()
        message.header.stamp = (self.node.get_clock().now() - Duration(seconds=scan.scan_time)).to_msg()
        message.header.frame_id = self._frame
        for name in ("angle_min", "angle_max", "angle_increment", "time_increment", "scan_time", "range_min",
                     "range_max"):
            setattr(message, name, float(getattr(scan, name)))
        message.ranges = array.array("f", scan.ranges.tobytes())
        message.intensities = array.array("f", scan.intensities.tobytes())
        self._publisher.publish(message)

    def served(self) -> list:
        return [f"pub:{self.topic}"] + [f"srv:{name}" for name in self._services.values()]


class _Depth:
    """B2: the camera's depth (depth.topic, 16UC1 millimetres, 0 = no return) and its camera_info (depth.info_topic),
    published by the camera node with each frame's stamp. The emulated depth is the colour render's own depth buffer,
    so it is registered to the colour image by construction: the depth facts must say the camera's frame, size,
    field of view, rate and node, and its registered stream is the depth stream itself."""

    SAME_AS_CAMERA = ("node", "frame_id", "width", "height", "hfov_deg", "rate_hz")

    def __init__(self, facts: _Facts, node, params: CameraParams):
        facts.check_type("depth.type")
        for field in self.SAME_AS_CAMERA:
            if facts.value(f"depth.{field}") != facts.value(f"camera.{field}"):
                raise ConfigError(f"car {facts.car!r}: fact 'depth.{field}' is {facts.value(f'depth.{field}')!r}, "
                                  f"camera.{field} is {facts.value(f'camera.{field}')!r}: the emulated depth is the "
                                  f"colour camera's own render, so they must be equal")
        if facts.value("depth.encoding") != "16UC1":
            raise ConfigError(f"car {facts.car!r}: fact 'depth.encoding' must be '16UC1' (millimetres)")
        self.topic, self.info_topic = facts.name("depth.topic"), facts.name("depth.info_topic")
        for key, own in (("depth.registered_topic", self.topic), ("depth.registered_info_topic", self.info_topic)):
            if facts.name(key) != own:
                raise ConfigError(f"car {facts.car!r}: fact {key!r} must be {own!r}: the emulated depth stream is "
                                  f"already registered to the colour image")
        qos = facts.depth("depth.qos_depth")
        self._image = node.create_publisher(Image, self.topic, qos)
        self._info = node.create_publisher(CameraInfo, self.info_topic, qos)
        self._params = params

    def publish(self, depth_m, header) -> None:
        width, height = self._params.width, self._params.height
        message = Image()
        message.header = header
        message.height, message.width = height, width
        message.encoding, message.is_bigendian, message.step = "16UC1", 0, 2 * width
        message.data = array.array("B", depth_mm(depth_m).tobytes())
        self._image.publish(message)
        f, cx, cy = self._params.focal_px, (width - 1) / 2, (height - 1) / 2
        info = CameraInfo()
        info.header = header
        info.height, info.width = height, width
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [f, 0.0, cx, 0.0, 0.0, f, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        self._info.publish(info)

    def served(self) -> list:
        return [f"pub:{self.topic}", f"pub:{self.info_topic}"]


class _Camera:
    """camera.node: emulated rgb8 frames at camera.rate_hz; all-black during camera_blackout. B2: with depth facts
    also the depth of each frame and its camera_info (_Depth; all zero, no return, during camera_blackout)."""

    def __init__(self, world, faults, car: str, context, rng):
        facts = _Facts(world, car)
        facts.check_type("camera.type")
        self._world, self._faults, self._car, self._rng = world, faults, car, rng
        self._params = facts.params(CameraParams, "camera")
        self.topic, self._frame = facts.name("camera.topic"), facts.text("camera.frame_id")
        self.node = _car_node(facts.text("camera.node"), context)
        self._publisher = self.node.create_publisher(Image, self.topic, facts.depth("camera.qos_depth"))
        self._depth = _Depth(facts, self.node, self._params) if world.has(car, "depth") else None
        self.node.create_timer(1.0 / facts.rate("camera.rate_hz"), self._tick)

    def _tick(self) -> None:
        now = sim_time(self._world)
        if _outbound_drop(self._faults, self._car, now):
            return
        if self._faults.active("camera_blackout", self._car, now):
            frame = black_frame(self._params)
            depth = np.zeros((self._params.height, self._params.width), np.float32)
        else:
            pose = CameraPose(*self._world.camera_pose(self._car))
            frame, depth = render_with_depth(self._world.scene().without(self._car), pose, self._params, self._rng)
        message = Image()
        message.header.stamp = self.node.get_clock().now().to_msg()
        message.header.frame_id = self._frame
        message.height, message.width = self._params.height, self._params.width
        message.encoding, message.is_bigendian, message.step = self._params.encoding, 0, 3 * self._params.width
        message.data = array.array("B", frame.tobytes())
        self._publisher.publish(message)
        if self._depth is not None:
            self._depth.publish(depth, message.header)

    def served(self) -> list:
        return [f"pub:{self.topic}"] + ([] if self._depth is None else self._depth.served())


class _Gripper:
    """gripper.node: Bool commands to the jaws (World.command_gripper); it publishes nothing, as the real car."""

    def __init__(self, world, faults, car: str, context):
        facts = _Facts(world, car)
        facts.check_type("gripper.type")
        self._world, self._faults, self._car = world, faults, car
        self._open_value = facts.value("gripper.open_value")
        if not isinstance(self._open_value, bool):
            raise ConfigError(f"car {car!r}: fact 'gripper.open_value' must be true or false, "
                              f"got {self._open_value!r}")
        self.topic = facts.name("gripper.topic")
        self.node = _car_node(facts.text("gripper.node"), context)
        self.node.create_subscription(Bool, self.topic, self._on_command, facts.depth("gripper.qos_depth"))

    def _on_command(self, message) -> None:
        now = sim_time(self._world)
        # link_drop: the message never reaches the car; gripper_stuck: it does, but the jaws do not move
        if self._faults.active("link_drop", self._car, now) or self._faults.active("gripper_stuck", self._car, now):
            return
        self._world.command_gripper(self._car, message.data == self._open_value)

    def served(self) -> list:
        return [f"sub:{self.topic}"]


class CarInterface:
    """Every node of one emulated car, served by the car's executor (one context = the car's domain)."""

    def __init__(self, world, faults, car: str, context, executor, rng, camera_executor=None):
        """camera_executor (B3): the camera node's own executor (its render never delays the drive bridge); None
        puts it on `executor` with the others."""
        self.car = car
        self._context, self._executor = context, executor
        self._bridge = _Bridge(world, faults, car, context)
        self._lidar = _Lidar(world, faults, car, context, rng) if world.has(car, "lidar") else None
        camera = _Camera(world, faults, car, context, rng) if world.has(car, "camera") else None
        gripper = _Gripper(world, faults, car, context) if world.has(car, "gripper") else None
        self._parts = tuple(p for p in (self._bridge, self._lidar, camera, gripper) if p is not None)
        self._manual = None
        for part in self._parts:
            (camera_executor if part is camera and camera_executor is not None else executor).add_node(part.node)

    def served(self) -> list:
        return [entry for part in self._parts for entry in part.served()]

    def bridge_state(self) -> dict:
        return self._bridge.state()

    def lidar_motor(self):
        """True / False for a car with a lidar, None without one."""
        return None if self._lidar is None else self._lidar.motor_on

    def reset(self) -> None:
        self._executor.create_task(self._reset_now)

    def _reset_now(self) -> None:
        self._bridge.reset()
        if self._lidar is not None:
            self._lidar.motor_on = True

    def start_manual_publisher(self, fault) -> None:
        self._executor.create_task(self._start_manual, fault)

    def stop_manual_publisher(self) -> None:
        self._executor.create_task(self._stop_manual)

    def _start_manual(self, fault) -> None:
        """A second /cmd_vel publisher from its own node, as `ros2 topic pub` from the Hive app looks."""
        self._stop_manual()
        node = rclpy.create_node(f"{MANUAL_NODE_PREFIX}{os.getpid()}{next(_MANUAL_SERIAL)}", context=self._context)
        publisher = node.create_publisher(Twist, self._bridge.cmd_topic, self._bridge.depth)
        twist = fault.detail("twist")
        if twist is not None:
            message = Twist()
            message.linear.x, message.angular.z = twist["linear_x"], twist["angular_z"]
            once = []

            def publish_once() -> None:
                once[0].cancel()
                publisher.publish(message)

            once.append(node.create_timer(MANUAL_TWIST_DELAY_S, publish_once))
        self._executor.add_node(node)
        self._manual = node

    def _stop_manual(self) -> None:
        if self._manual is not None:
            self._executor.remove_node(self._manual)
            self._manual.destroy_node()
            self._manual = None

    def destroy(self) -> None:
        """Destroy every node (after the executor stopped)."""
        self._stop_manual()
        for part in self._parts:
            part.node.destroy_node()
