#!/usr/bin/env python3
"""A tiny stand-in car for the tools' tests (scripts/tests only; it is not the emulator).

    stub_car.py --domain N [--no-scan] [--bad-step] [--hold S]

One process, one rclpy Context in ROS domain N (never the default context), one executor thread:

- node stub_sensors: /scan sensor_msgs/msg/LaserScan at 10 Hz (frame laser, 360 beams, every 4th +inf),
  /camera/raw sensor_msgs/msg/Image at 5 Hz (16 x 12 rgb8, every pixel (10, 20, 30), frame camera) and the
  service /stub_start_motor (std_srvs/srv/Empty);
- node stub_bridge: subscribes /cmd_vel (geometry_msgs/msg/Twist) and publishes on /ros_data
  (std_msgs/msg/String) the serial line the lid-bot bridge writes for it (motor_commands.py:30-51), and
  the last line again every 0.5 s.

--no-scan keeps the /scan publisher but never publishes on it (a silent lidar). --bad-step publishes
images whose step does not match their data. --hold ends the process after S seconds (default 120) so a
stray stub cannot live on. SIGINT / SIGTERM shut the context down and exit 0.
"""
import argparse
import math
import os
import signal
import sys
import threading

import rclpy
from geometry_msgs.msg import Twist
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from std_srvs.srv import Empty

BEAMS = 360
WIDTH, HEIGHT, PIXEL = 16, 12, bytes((10, 20, 30))
WHEEL_BASE_M, FULL_SCALE_MPS, PWM_MAX = 0.2032, 0.5, 255


def serial_line(linear_x, angular_z):
    """motor_commands.py:30-51 for a finite Twist."""
    left = linear_x - angular_z * WHEEL_BASE_M / 2
    right = linear_x + angular_z * WHEEL_BASE_M / 2
    left_pwm = min(int(abs(left) / FULL_SCALE_MPS * PWM_MAX), PWM_MAX)
    right_pwm = min(int(abs(right) / FULL_SCALE_MPS * PWM_MAX), PWM_MAX)
    return f"{left_pwm},{0 if left < 0 else 1},{right_pwm},{0 if right < 0 else 1}\n"


def scan_message(node):
    msg = LaserScan()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = "laser"
    msg.angle_min, msg.angle_max = -math.pi, math.pi
    msg.angle_increment = 2 * math.pi / (BEAMS - 1)
    msg.scan_time, msg.time_increment = 0.1, 0.1 / (BEAMS - 1)
    msg.range_min, msg.range_max = 0.15, 12.0
    msg.ranges = [math.inf if i % 4 == 0 else 1.0 + 0.001 * (i % 10) for i in range(BEAMS)]
    msg.intensities = [0.0 if i % 4 == 0 else 47.0 for i in range(BEAMS)]
    return msg


def image_message(node, bad_step):
    msg = Image()
    msg.header.stamp = node.get_clock().now().to_msg()
    msg.header.frame_id = "camera"
    msg.width, msg.height, msg.encoding, msg.is_bigendian = WIDTH, HEIGHT, "rgb8", 0
    msg.step = 3 * WIDTH + (1 if bad_step else 0)
    msg.data = PIXEL * (WIDTH * HEIGHT)
    return msg


def build_nodes(context, args):
    sensors = rclpy.create_node("stub_sensors", context=context)
    bridge = rclpy.create_node("stub_bridge", context=context)
    scan_pub = sensors.create_publisher(LaserScan, "/scan", 10)
    image_pub = sensors.create_publisher(Image, "/camera/raw", 10)
    sensors.create_service(Empty, "/stub_start_motor", lambda request, response: response)
    if not args.no_scan:
        sensors.create_timer(0.1, lambda: scan_pub.publish(scan_message(sensors)))
    sensors.create_timer(0.2, lambda: image_pub.publish(image_message(sensors, args.bad_step)))
    ros_data = bridge.create_publisher(String, "/ros_data", 10)
    last = {"line": serial_line(0.0, 0.0)}

    def on_cmd(msg):
        if math.isfinite(msg.linear.x) and math.isfinite(msg.angular.z):
            last["line"] = serial_line(msg.linear.x, msg.angular.z)
            ros_data.publish(String(data=last["line"]))

    bridge.create_subscription(Twist, "/cmd_vel", on_cmd, 10)
    bridge.create_timer(0.5, lambda: ros_data.publish(String(data=last["line"])))
    return sensors, bridge


def spin(executor):
    try:
        executor.spin()
    except ExternalShutdownException:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(prog="stub_car.py", description="Stand-in car for the tools' tests.")
    parser.add_argument("--domain", type=int, required=True, help="ROS domain id to join")
    parser.add_argument("--no-scan", action="store_true", help="keep /scan advertised but publish nothing")
    parser.add_argument("--bad-step", action="store_true", help="publish images with a wrong step")
    parser.add_argument("--hold", type=float, default=120.0, help="exit after this many seconds")
    args = parser.parse_args(argv)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    context = Context()
    rclpy.init(context=context, domain_id=args.domain)
    executor = SingleThreadedExecutor(context=context)
    for node in build_nodes(context, args):
        executor.add_node(node)
    thread = threading.Thread(target=spin, args=(executor,), name="stub-spin")
    thread.start()
    print(f"stub_car: pid {os.getpid()} domain {args.domain} ready "
          f"(no_scan={args.no_scan}, bad_step={args.bad_step})", flush=True)
    stop.wait(args.hold)
    context.try_shutdown()
    thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
