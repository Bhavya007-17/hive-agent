"""Phase B3 behaviour node of one camera robot, on the agent machine in the car's ROS domain (scripts/perception_up.sh
starts it with the perception node and the visual odometry).

    python -m hive_car_stack.behavior_node --root <repo> --robot <id> --profile laptop|desktop

    serves       /hive/behavior/start   hive_interfaces/srv/FleetControl: command "turn" args_json {"deg": 90}
                                        | command "drive" args_json {"m": 0.5} -> ok, result_json {"id", "mode", ...}
                 /hive/behavior/cancel  hive_interfaces/srv/FleetControl: command "cancel" -> ok, result_json
    publishes    /hive/behavior/state   std_msgs/String JSON (hive.behavior-state.v1) at behavior.state_hz (10 Hz)
                 /hive/cmd_vel_nav      geometry_msgs/Twist, the cmd guard's nav input, at behavior.control_hz while a
                                        behaviour moves (the guard's caps and deadman apply; rule 5)
    subscribes   /hive/vo/odom (nav_msgs/Odometry: rtabmap rgbd_odometry; covariance >= 9999 = lost),
                 /hive/perception/state (the depth bumper), /hive/guard_state (the guard's mode and floor)

At every start the behaviour configuration is built again (hive_agent.calib.behavior.behavior_config): a new
calibration is used at once, a due one refuses the start (calibration_due). The logic is behavior_core (pure).
"""
import argparse
import itertools
import json
import sys
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from hive_car_stack import behavior_core as core

NODE_NAME = "hive_behavior"
START_SERVICE, CANCEL_SERVICE = "/hive/behavior/start", "/hive/behavior/cancel"
STATE_TOPIC, NAV_TOPIC = "/hive/behavior/state", "/hive/cmd_vel_nav"
VO_TOPIC, PERCEPTION_TOPIC, GUARD_TOPIC = "/hive/vo/odom", "/hive/perception/state", "/hive/guard_state"
LOST_COVARIANCE = 9999.0  # rtabmap's null odometry when lost (publish_null_when_lost)
GUARD_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                       history=HistoryPolicy.KEEP_LAST, depth=10)  # as the guard's own inputs (cmd_guard.QOS)
SENSOR_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE)


def stamp_of(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def vo_of(msg, recv) -> core.Vo:
    from hive_agent.calib.frames import quat_to_rot
    q, p = msg.pose.pose.orientation, msg.pose.pose.position
    lost = msg.pose.covariance[0] >= LOST_COVARIANCE or (q.x == q.y == q.z == q.w == 0.0)
    rot = (1, 0, 0, 0, 1, 0, 0, 0, 1) if lost else tuple(quat_to_rot(q.x, q.y, q.z, q.w).ravel())
    return core.Vo(stamp_of(msg.header), recv, rot, (p.x, p.y, p.z), bool(lost))


class BehaviorNode:
    def __init__(self, node, root, robot_id, profile, config_fn):
        from geometry_msgs.msg import Twist
        from hive_interfaces.srv import FleetControl
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String
        self.node, self.root, self.robot_id, self.profile = node, root, robot_id, profile
        self.config_fn = config_fn
        self._Twist, self._String = Twist, String
        self.lock = threading.Lock()
        self.vo = None
        self.vo_count = 0
        self.state_raw, self.state_recv = None, None
        self.guard = None
        self.behavior = None
        self.last = None
        self.cfg = None
        self.ids = itertools.count(1)
        node.create_subscription(Odometry, VO_TOPIC, self._on_vo, SENSOR_QOS)
        node.create_subscription(String, PERCEPTION_TOPIC, self._on_perception, 10)
        node.create_subscription(String, GUARD_TOPIC, self._on_guard, GUARD_QOS)
        self.nav_pub = node.create_publisher(Twist, NAV_TOPIC, GUARD_QOS)
        self.state_pub = node.create_publisher(String, STATE_TOPIC, 10)
        node.create_service(FleetControl, START_SERVICE, self._on_start)
        node.create_service(FleetControl, CANCEL_SERVICE, self._on_cancel)
        first = config_fn()
        self.cfg = first
        pol = first["policy"]
        node.create_timer(1.0 / pol["behavior.control_hz"], self._control)
        node.create_timer(1.0 / pol["behavior.state_hz"], self._publish_state)

    # --- inputs
    def _on_vo(self, msg):
        with self.lock:
            self.vo = vo_of(msg, time.monotonic())
            self.vo_count += 1

    def _on_perception(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            data = {"error": "unparsable perception state"}
        with self.lock:
            self.state_raw, self.state_recv = data, time.monotonic()

    def _on_guard(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.guard = (data.get("mode"), data.get("floor_mps"), time.monotonic())

    def _percept(self, basis):
        if self.state_raw is None:
            return None
        return core.percept_of(self.state_raw, self.state_recv, basis)

    def _guard_mode(self, now):
        if self.guard is None or now - self.guard[2] > 2.0:   # the guard publishes its state at 10 Hz
            return None
        return self.guard[0]

    # --- services
    @staticmethod
    def _answer(response, ok, body):
        response.ok, response.result_json = ok, json.dumps(body)
        return response

    def _on_start(self, request, response):
        try:
            args = json.loads(request.args_json) if request.args_json.strip() else {}
            if not isinstance(args, dict):
                raise ValueError("args_json must be a JSON object")
            kind = request.command
            key = {"turn": "deg", "drive": "m"}.get(kind)
            if key is None:
                raise core.Refused("bad_target", f"command must be 'turn' or 'drive', got {kind!r}")
            if set(args) != {key}:
                raise core.Refused("bad_target", f"{kind} takes exactly {{{key!r}: number}}, got {sorted(args)}")
            cfg = self.config_fn()
            now = time.monotonic()
            with self.lock:
                if self.behavior is not None and self.behavior.status == core.RUNNING:
                    raise core.Refused("busy", f"behaviour {self.behavior.ident} is running; cancel it first")
                guard_floor = None if self.guard is None else self.guard[1]
                if cfg.get("calibrated") and guard_floor != cfg["self"]["floor"]["wheel_mps"]:
                    raise core.Refused("guard_floor_stale",
                                       f"the guard's floor is {guard_floor} m/s, the calibration's "
                                       f"{cfg['self']['floor']['wheel_mps']} m/s: restart the car stack")
                ident = f"b{next(self.ids)}"
                self.behavior = core.start(kind, args[key], cfg, now, self.vo, self._percept(cfg["bumper"]["basis"]),
                                           self._guard_mode(now), ident)
                self.cfg = cfg
                body = self.behavior.state(now)
        except core.Refused as exc:
            return self._answer(response, False, {"error": str(exc), "code": exc.code})
        except Exception as exc:  # a bad request never kills the node
            return self._answer(response, False, {"error": f"{type(exc).__name__}: {exc}", "code": "bad_request"})
        self.node.get_logger().info(f"start {ident}: {kind} {args[key]} ({body['mode']})")
        return self._answer(response, True, body)

    def _on_cancel(self, request, response):
        if request.command != "cancel":
            return self._answer(response, False, {"error": f"command must be 'cancel', got {request.command!r}"})
        now = time.monotonic()
        with self.lock:
            if self.behavior is None or self.behavior.status != core.RUNNING:
                return self._answer(response, True, {"cancelled": None})
            self.behavior.cancel(now)
            body = self.behavior.state(now)
        self._send(core.STOP)
        return self._answer(response, True, body)

    # --- control
    def _send(self, out):
        twist = self._Twist()
        if out != core.STOP:
            twist.linear.x, twist.angular.z = float(out[0]), float(out[1])
        self.nav_pub.publish(twist)

    def _control(self):
        now = time.monotonic()
        with self.lock:
            b = self.behavior
            if b is None:
                return
            before = b.status
            out = b.step(now, self.vo, self._percept(b.cfg["bumper"]["basis"]), self._guard_mode(now))
            if before == core.RUNNING and b.status != core.RUNNING:
                self.last = b.state(now)
                self.node.get_logger().info(f"{b.ident} {b.status} {b.reason or ''}: achieved {self.last['achieved']}")
        if out is not None:
            self._send(out)

    def _publish_state(self):
        now = time.monotonic()
        with self.lock:
            vo = self.vo
            b = self.behavior
            current = b.state(now) if b is not None else None
            guard = self._guard_mode(now)
            doc = {"schema": core.SCHEMA_STATE, "stamp": round(time.time(), 3), "robot_id": self.robot_id,
                   "behavior": current, "last": self.last, "guard_mode": guard,
                   "calibration": {"ok": bool(self.cfg and self.cfg.get("calibrated")),
                                   "due": None if self.cfg is None else self.cfg.get("due")},
                   "vo": None if vo is None else {"ok": not vo.lost and now - vo.recv < 1.0, "lost": vo.lost,
                                                  "age_s": round(now - vo.recv, 3), "readings": self.vo_count}}
        self.state_pub.publish(self._String(data=json.dumps(doc)))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="behavior_node")
    parser.add_argument("--root", required=True)
    parser.add_argument("--robot", required=True)
    parser.add_argument("--profile", required=True, choices=("laptop", "desktop"))
    args = parser.parse_args(argv)
    from hive_agent.calib.behavior import behavior_config

    def config_fn():
        return behavior_config(args.root, args.robot, args.profile)
    rclpy.init(args=[])
    node = rclpy.create_node(NODE_NAME)
    behavior = BehaviorNode(node, args.root, args.robot, args.profile, config_fn)
    cfg = behavior.cfg
    node.get_logger().info(f"{args.robot} ({args.profile}): calibrated {cfg['calibrated']}"
                           f"{'' if cfg['calibrated'] else ' (' + str(cfg['due']) + ')'}; bumper basis "
                           f"{cfg['bumper']['basis']}, {cfg['bumper']['reference']}; serving {START_SERVICE}, "
                           f"{CANCEL_SERVICE}; state {STATE_TOPIC}")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        with behavior.lock:
            running = behavior.behavior is not None and behavior.behavior.status == core.RUNNING
        if running:
            behavior._send(core.STOP)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
