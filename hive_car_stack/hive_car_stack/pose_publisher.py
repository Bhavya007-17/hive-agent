"""The pose publisher of the A6 nav stack: where the car is in the map, and whether that can be trusted.

At rate_hz it looks up map -> base_frame (slam_toolbox's map -> odom composed with icp_odometry's odom -> base) and
publishes, in the car's ROS domain:

    /hive/robot_pose          geometry_msgs/PoseStamped in the map frame, stamped with the transform's own time;
                              only when a transform exists (never a made-up pose)
    /hive/localization_state  std_msgs/String, JSON with exactly {"ok": bool, "epoch": int, "age_s": float | null}

ok: a transform exists, it is at most max_age_s old (age_s = now - its stamp; a stamp more than CLOCK_SLACK_S in the
future is not trusted) and it is newer than the last SLAM reset. The epoch names the map the pose is in: it is read
from epoch_file and incremented once at start (a new stack = a new SLAM session = a new map) and on every reset
through this node's /hive/localization/reset (std_srvs/Trigger), which calls slam_toolbox's reset service. A place
taught in another epoch is in another map (navigate_to refuses it). A corrupt epoch file stops the node: unknown
never defaults.

    python -m hive_car_stack.pose_publisher --ros-args --params-file <pose.yaml from scripts/nav_params.py>
"""
import json
import math
import os
import sys
import threading
from pathlib import Path

STATE_KEYS = ("ok", "epoch", "age_s")
CLOCK_SLACK_S = 0.2
RESET_TIMEOUT_S = 5.0


class EpochError(ValueError):
    """An epoch file that is not one non-negative integer: the node refuses to start."""


def state_text(ok, epoch, age_s):
    """The /hive/localization_state document (JSON text, exactly STATE_KEYS)."""
    return json.dumps({"ok": bool(ok), "epoch": int(epoch), "age_s": None if age_s is None else round(age_s, 3)})


def judge(age_s, after_reset, max_age_s):
    """ok of one lookup: a transform (age_s not None) at most max_age_s old, not from the future, after the last
    reset."""
    return age_s is not None and -CLOCK_SLACK_S <= age_s <= max_age_s and bool(after_reset)


def read_epoch(path):
    """The epoch in path; 0 when the file does not exist yet. EpochError when it is not one integer >= 0."""
    path = Path(path)
    if not path.exists():
        return 0
    text = path.read_text(encoding="utf-8")
    word = text.strip()
    if not word.isdigit():
        raise EpochError(f"epoch file {path} holds {text!r}, not one integer >= 0: fix or remove it by hand "
                         "(removing it restarts the count, and places taught before must be taught again)")
    return int(word)


def next_epoch(path):
    """Increment the epoch in path (atomically) and return the new one."""
    path = Path(path)
    epoch = read_epoch(path) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(f"{epoch}\n", encoding="utf-8")
    os.replace(tmp, path)
    return epoch


def yaw_of(x, y, z, w):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main(argv=None):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.time import Time
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from tf2_ros import Buffer, TransformListener

    rclpy.init(args=argv if argv is not None else sys.argv)
    node = rclpy.create_node("hive_pose_publisher")
    p = {name: node.declare_parameter(name, default).value for name, default in (
        ("robot_id", ""), ("map_frame", "map"), ("base_frame", ""), ("rate_hz", 5.0), ("max_age_s", 0.0),
        ("pose_topic", "/hive/robot_pose"), ("state_topic", "/hive/localization_state"), ("epoch_file", ""),
        ("reset_service", "/slam_toolbox/reset"))}
    missing = [k for k in ("robot_id", "base_frame", "epoch_file") if not p[k]] + \
        [k for k in ("rate_hz", "max_age_s") if not p[k] > 0]
    if missing:
        node.get_logger().fatal(f"parameters missing or not > 0: {', '.join(missing)} (scripts/nav_params.py)")
        return 2
    try:
        epoch = [next_epoch(p["epoch_file"])]
    except (EpochError, OSError) as exc:
        node.get_logger().fatal(f"cannot take the next epoch: {exc}")
        node.destroy_node()
        rclpy.try_shutdown()
        return 1
    lock = threading.Lock()
    reset_after = [None]  # rclpy Time of the last reset: older transforms are the old map's
    buffer = Buffer()
    TransformListener(buffer, node, spin_thread=False)
    pose_pub = node.create_publisher(PoseStamped, p["pose_topic"], 10)
    state_pub = node.create_publisher(String, p["state_topic"], 10)

    def tick():
        try:
            t = buffer.lookup_transform(p["map_frame"], p["base_frame"], Time())
        except Exception:  # noqa: BLE001 - no transform (yet, or any more): not ok, no pose
            t = None
        with lock:
            current, after = epoch[0], reset_after[0]
        age = None
        if t is not None:
            stamp = Time.from_msg(t.header.stamp)
            age = (node.get_clock().now() - stamp).nanoseconds / 1e9
            msg = PoseStamped()
            msg.header.stamp, msg.header.frame_id = t.header.stamp, p["map_frame"]
            tr = t.transform
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = \
                tr.translation.x, tr.translation.y, tr.translation.z
            msg.pose.orientation = tr.rotation
            pose_pub.publish(msg)
        fresh_epoch = t is not None and (after is None or Time.from_msg(t.header.stamp) > after)
        state_pub.publish(String(data=state_text(judge(age, fresh_epoch, p["max_age_s"]), current, age)))

    node.create_timer(1.0 / p["rate_hz"], tick, callback_group=MutuallyExclusiveCallbackGroup())
    reset_client = None
    try:
        from slam_toolbox.srv import Reset
        reset_client = node.create_client(Reset, p["reset_service"], callback_group=ReentrantCallbackGroup())
    except ImportError:
        node.get_logger().warn("slam_toolbox.srv not importable: /hive/localization/reset is refused")

    def on_reset(_request, response):
        if reset_client is None or not reset_client.wait_for_service(timeout_sec=1.0):
            response.success, response.message = False, f"{p['reset_service']} is not available: epoch unchanged"
            return response
        future = reset_client.call_async(Reset.Request())
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(RESET_TIMEOUT_S) or future.result() is None or future.result().result != 0:
            response.success, response.message = False, "the SLAM reset failed or timed out: epoch unchanged"
            return response
        with lock:
            reset_after[0] = node.get_clock().now()
            epoch[0] = next_epoch(p["epoch_file"])
            response.success, response.message = True, f"SLAM reset: epoch {epoch[0]}"
        node.get_logger().info(response.message)
        return response

    node.create_service(Trigger, "/hive/localization/reset", on_reset, callback_group=ReentrantCallbackGroup())
    node.get_logger().info(f"{p['robot_id']}: {p['map_frame']} -> {p['base_frame']} at {p['rate_hz']:g} Hz on "
                           f"{p['pose_topic']}, {p['state_topic']}; epoch {epoch[0]} ({p['epoch_file']})")
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
