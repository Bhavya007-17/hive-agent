"""A read that returns a NEW message of a stamped topic.

An AgenticROS read (ros2_subscribe_once) returns the topic's latest message: two reads within one sensor period
return the same scan (seen on the emulated lidar: identical header stamps, then one period apart). A read step of a
skill, and a teach baseline, need one new message per read. read_newer re-reads, RETRY_S apart, until the header
stamp is newer than `after`, within the read's own timeout; without one it raises NoNewMessage (the caller reports
SENSOR_STALE), never the old message. A message without a header stamp is returned as it is, for the caller to judge.

map_pose_of parses a geometry_msgs/PoseStamped of the map frame (the nav stack's /hive/robot_pose) for teach place
and navigate_to alike.
"""
import asyncio
import math
import time

RETRY_S = 0.05


class NotInMap(ValueError):
    """A pose of another frame than map: no map pose (the nav stack's pose_publisher is not what publishes it)."""


def map_pose_of(message):
    """(x, y, yaw) of a PoseStamped of the map frame. NotInMap for another frame; ValueError when it is no
    PoseStamped or holds a value that is not a finite number (a bool is no number)."""
    if not isinstance(message, dict):
        raise ValueError(f"not a geometry_msgs/PoseStamped: {type(message).__name__}")
    header = message.get("header")
    frame = header.get("frame_id") if isinstance(header, dict) else None
    if frame != "map":
        raise NotInMap(f"the pose is in frame {frame}, not map")
    try:
        p, q = message["pose"]["position"], message["pose"]["orientation"]
        values = [p["x"], p["y"], q["x"], q["y"], q["z"], q["w"]]
    except (KeyError, TypeError):
        raise ValueError("not a geometry_msgs/PoseStamped") from None
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
        raise ValueError(f"the pose holds a value that is not a finite number: {values}")
    x, y, qx, qy, qz, qw = (float(v) for v in values)
    return x, y, math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


class NoNewMessage(Exception):
    """No message newer than `after` arrived on the topic within the read's timeout."""

    def __init__(self, topic, after, timeout_ms, reads):
        super().__init__(f"{topic}: no message newer than stamp {after} within {timeout_ms} ms ({reads} reads)")
        self.topic, self.after, self.timeout_ms, self.reads = topic, after, timeout_ms, reads


def stamp_of(message):
    """(sec, nanosec) of a message's header stamp, or None."""
    if not isinstance(message, dict):
        return None
    stamp = (message.get("header") or {}).get("stamp") or {}
    sec, nsec = stamp.get("sec"), stamp.get("nanosec")
    ok = all(isinstance(v, int) and not isinstance(v, bool) for v in (sec, nsec))
    return (sec, nsec) if ok else None


async def read_newer(client, topic, mtype, timeout_ms, *, after=None, clock=time.monotonic, sleep=asyncio.sleep):
    """The first read result whose message is newer than `after` (None: any message), within timeout_ms."""
    deadline = clock() + timeout_ms / 1000
    reads = 0
    while True:
        remaining_ms = int((deadline - clock()) * 1000)
        if remaining_ms <= 0:
            raise NoNewMessage(topic, after, timeout_ms, reads)
        result = await client.read(topic, mtype, remaining_ms)
        reads += 1
        stamp = None if getattr(result, "truncated", False) else stamp_of(result.message)
        if after is None or stamp is None or stamp > after:
            return result
        await sleep(min(RETRY_S, max(0.0, deadline - clock())))
