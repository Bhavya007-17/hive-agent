"""B5: drop a real car's own body from its lidar scan before ICP, SLAM and Nav2 see it (on the agent machine; nothing
runs on the car). A real lidar sees parts of the car it rides on (lidar_01's Pi stack at 0.13 m): static points in
the laser frame pull ICP toward no motion, SLAM smears them, and collision_monitor would stop the car for its own
body. Two modes, both publishing the scan unchanged except the dropped returns, set to +inf (no return):

  box    the returns inside the body's CAD footprint box (from the axle midpoint, x ahead, y left) plus a margin,
         seen through the lidar mount (x, y, yaw of the laser in the base frame): nav (scripts/nav_params.py on a
         body with a CAD, the mount self_measured)
  learn  the beams that return in at least `share` of the scans nearer than the body's reach while the car stands
         still for the first learn_s seconds (hive_agent.calib.lidar.self_mask), then those beams: calibration,
         which measures the mount and so cannot use the box

    python3 -m hive_car_stack.self_filter --in /scan --out /hive/scan_body_filtered \\
        box --mount X Y YAW --box REAR FRONT RIGHT LEFT --margin M
    python3 -m hive_car_stack.self_filter --in /scan --out /hive/calib/scan learn --learn-s S --reach R --share SH

The node logs once a second how many returns it dropped and, in learn mode, the beams it learnt.
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np

from hive_agent.calib.lidar import self_mask

BOX_KEYS = ("rear_m", "front_m", "right_m", "left_m")


def _valid(ranges, range_min, range_max):
    r = np.asarray(ranges, dtype=float)
    return r, np.isfinite(r) & (r >= range_min) & (r <= range_max)


def box_mask(ranges, angle_min, angle_increment, range_min, range_max, mount, box, margin_m):
    """bool per beam: a valid return whose point, in the base frame through mount (x, y, yaw), lies inside the box
    {rear_m, front_m, right_m, left_m} grown by margin_m. Raises ValueError on a box or margin that is not one."""
    if not all(k in box for k in BOX_KEYS) or not (box["front_m"] > box["rear_m"] and box["left_m"] > box["right_m"]):
        raise ValueError(f"the body box needs front_m > rear_m and left_m > right_m, got {box}")
    if not (math.isfinite(margin_m) and margin_m >= 0):
        raise ValueError(f"the margin must be a number >= 0, got {margin_m!r}")
    r, valid = _valid(ranges, range_min, range_max)
    theta = angle_min + angle_increment * np.arange(r.size)
    lx, ly = np.where(valid, r, 0.0) * np.cos(theta), np.where(valid, r, 0.0) * np.sin(theta)
    mx, my, myaw = mount
    bx = mx + math.cos(myaw) * lx - math.sin(myaw) * ly
    by = my + math.sin(myaw) * lx + math.cos(myaw) * ly
    inside = ((bx >= box["rear_m"] - margin_m) & (bx <= box["front_m"] + margin_m)
              & (by >= box["right_m"] - margin_m) & (by <= box["left_m"] + margin_m))
    return valid & inside


def filtered(ranges, drop):
    """A new ranges array: the dropped beams set to +inf, every other value as it was."""
    out = np.array(ranges, dtype=float, copy=True)
    out[np.asarray(drop, dtype=bool)] = math.inf
    return out


class Learner:
    """Collects the scans of a standing car; mask() gives the beams of its own body (self_mask)."""

    def __init__(self, reach_m, share, range_min, range_max):
        self.reach_m, self.share, self.range_min, self.range_max = reach_m, share, range_min, range_max
        self.scans = []

    def add(self, ranges):
        self.scans.append(np.asarray(ranges, dtype=float))

    def mask(self):
        if not self.scans:
            raise ValueError("no scan was learnt: the lidar published nothing while the car stood still")
        drop, _ = self_mask(self.scans, self.range_min, self.range_max, self.reach_m, self.share)
        return drop


# ------------------------------------------------------------------------------------------------ the node


def _parser():
    p = argparse.ArgumentParser(prog="self_filter", description=__doc__.split("\n")[0])
    p.add_argument("--in", dest="topic_in", required=True)
    p.add_argument("--out", dest="topic_out", required=True)
    sub = p.add_subparsers(dest="mode", required=True)
    b = sub.add_parser("box")
    b.add_argument("--mount", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW"))
    b.add_argument("--box", type=float, nargs=4, required=True, metavar=("REAR", "FRONT", "RIGHT", "LEFT"))
    b.add_argument("--margin", type=float, required=True)
    learn = sub.add_parser("learn")
    learn.add_argument("--learn-s", type=float, required=True)
    learn.add_argument("--reach", type=float, required=True)
    learn.add_argument("--share", type=float, required=True)
    return p


def main(argv=None):
    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    args, ros_args = _parser().parse_known_args(sys.argv[1:] if argv is None else argv)
    box = dict(zip(BOX_KEYS, args.box)) if args.mode == "box" else None
    if box is not None:
        box_mask(np.ones(1), 0.0, 0.1, 0.0, 1.0, tuple(args.mount), box, args.margin)  # refuse a bad box at start
    rclpy.init(args=ros_args)
    node = rclpy.create_node("hive_self_filter")
    log = node.get_logger()
    # reliable out: a reliable publisher serves reliable subscribers (rtabmap icp_odometry's default qos_scan) and
    # best-effort ones (Nav2's costmaps, collision_monitor); a best-effort one would starve ICP (B5 lab smoke)
    reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                          history=HistoryPolicy.KEEP_LAST, depth=10)
    pub = node.create_publisher(LaserScan, args.topic_out, reliable)
    state = {"learner": None, "drop": None, "t0": None, "dropped": 0, "scans": 0}

    def on_scan(msg):
        now = node.get_clock().now().nanoseconds * 1e-9
        if args.mode == "box":
            drop = box_mask(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max,
                            tuple(args.mount), box, args.margin)
        else:
            if state["t0"] is None:
                state["t0"] = now
                state["learner"] = Learner(args.reach, args.share, msg.range_min, msg.range_max)
            if state["drop"] is None:
                if now - state["t0"] < args.learn_s:
                    state["learner"].add(msg.ranges)
                    return  # nothing is published while learning: the consumer starts on filtered scans only
                state["drop"] = state["learner"].mask()
                beams = [int(i) for i in np.nonzero(state["drop"])[0]]
                log.info(f"learnt {len(beams)} beams of the car's own body from {len(state['learner'].scans)} "
                         f"scans: {beams}")
            drop = state["drop"] if len(state["drop"]) == len(msg.ranges) else np.zeros(len(msg.ranges), bool)
        out = LaserScan()
        out.header, out.angle_min, out.angle_max = msg.header, msg.angle_min, msg.angle_max
        out.angle_increment, out.time_increment, out.scan_time = msg.angle_increment, msg.time_increment, \
            msg.scan_time
        out.range_min, out.range_max, out.intensities = msg.range_min, msg.range_max, msg.intensities
        out.ranges = [float(v) for v in filtered(msg.ranges, drop)]
        pub.publish(out)
        state["dropped"] += int(np.count_nonzero(drop))
        state["scans"] += 1

    def report():
        if state["scans"]:
            log.info(f"{state['scans']} scans, {state['dropped'] / state['scans']:.1f} returns dropped per scan")
            state["dropped"] = state["scans"] = 0

    node.create_subscription(LaserScan, args.topic_in, on_scan, qos_profile_sensor_data)
    node.create_timer(1.0, report)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
