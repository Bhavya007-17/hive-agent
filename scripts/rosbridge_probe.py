#!/usr/bin/env python3
"""Rosbridge probe: every robot of the active fleet, seen through its rosbridge websocket.

    python3 scripts/rosbridge_probe.py [--robot ID]... [--seconds 5] [--frame-dir DIR] [--root DIR]

For each robot (default: all of fleet.<profile>.yaml) it connects to ws://127.0.0.1:<rosbridge_port> (the robot's
rosbridge runs on this machine on both profiles; on the desktop scripts/car_bridges_up.sh starts it) and

- lists every topic with its type (/rosapi/topics);
- checks that the topics the robot's body facts name (command, lidar, camera, gripper, debug) are there
  with the stated type, so a dead sensor node cannot pass as "nothing to probe";
- subscribes to every sensor_msgs/msg/LaserScan topic for --seconds: message count, rate, frame_id, number
  of ranges and how many of them are finite in the last message;
- receives one frame of every sensor_msgs/msg/Image topic, checks len(data) == step * height and saves it
  as PNG under --frame-dir (default runs/selfcheck/a0e/).

What to probe is decided from topic types and facts, never from a robot id. Every line names the robot's
evidence class: an emulated robot's output is labelled emulated. Every connect has its own timeout: on the
laptop a closed localhost port does not refuse, it hangs.

Prints `ROSBRIDGE PROBE: PASS` only when every robot answered and every expected and sensor topic
delivered; otherwise the reasons and `ROSBRIDGE PROBE: FAIL`.
Exit status: 0 pass, 1 fail, 2 usage error.
"""
import argparse
import base64
import binascii
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import body
import fleet

SCAN_TYPE = "sensor_msgs/msg/LaserScan"
IMAGE_TYPE = "sensor_msgs/msg/Image"
STRING_TYPE = "std_msgs/msg/String"
CONNECT_TIMEOUT_S = 3.0
SERVICE_TIMEOUT_S = 10.0
IMAGE_TIMEOUT_S = 10.0
MAX_MESSAGE_BYTES = 1 << 26
DEFAULT_SECONDS = 5.0
DEFAULT_FRAME_DIR = Path("runs") / "selfcheck" / "a0e"
CHANNELS = {"rgb8": 3, "bgr8": 3, "mono8": 1}
EXPECTED_GROUPS = (("drive.cmd_topic", "drive.cmd_type"), ("lidar.topic", "lidar.type"),
                   ("camera.topic", "camera.type"), ("gripper.topic", "gripper.type"))


class RosbridgeError(Exception):
    """A rosbridge that cannot be reached, closed the connection, or answered outside the protocol."""


class ProbeError(Exception):
    """A message that does not hold what its type promises."""


# ------------------------------------------------------------------------------------- websocket client


class RosbridgeClient:
    """A blocking rosbridge v2 client on tornado's websocket (the library rosbridge itself ships with).

    It owns its asyncio loop and runs it only inside its own calls, so it needs no thread. Tornado is
    imported here, not at module import.
    """

    def __init__(self, url, connect_timeout_s=CONNECT_TIMEOUT_S):
        import asyncio
        from tornado.httpclient import HTTPRequest
        from tornado.websocket import websocket_connect

        self.url = url
        self._asyncio = asyncio
        self._loop = asyncio.new_event_loop()
        self._ids = itertools.count(1)
        self._advertised = frozenset()
        self._connection = None

        async def connect():
            request = HTTPRequest(url, connect_timeout=connect_timeout_s, request_timeout=connect_timeout_s)
            return await asyncio.wait_for(websocket_connect(request, max_message_size=MAX_MESSAGE_BYTES),
                                          connect_timeout_s + 1.0)

        try:
            self._connection = self._loop.run_until_complete(connect())
        except Exception as exc:  # noqa: BLE001 - refused, timed out, not a websocket: all "cannot connect"
            self._loop.close()
            raise RosbridgeError(f"cannot connect to {url} within {connect_timeout_s:g} s "
                                 f"({type(exc).__name__}: {exc}): is the rosbridge of this robot running?") from exc

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def _send(self, message):
        if self._connection is None:
            raise RosbridgeError(f"the connection to {self.url} is closed")

        async def write():
            await self._connection.write_message(json.dumps(message, allow_nan=False))

        try:
            self._loop.run_until_complete(write())
        except Exception as exc:  # noqa: BLE001 - tornado raises WebSocketClosedError and stream errors
            raise RosbridgeError(f"cannot write to {self.url}: {type(exc).__name__}: {exc}") from exc

    async def _read(self, deadline):
        """The next JSON message, None when `deadline` (monotonic) passes first."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        try:
            raw = await self._asyncio.wait_for(self._connection.read_message(), remaining)
        except self._asyncio.TimeoutError:
            return None
        if raw is None:
            raise RosbridgeError(f"{self.url} closed the connection")
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise RosbridgeError(f"{self.url} sent a message that is not JSON: {exc}") from exc

    def call_service(self, service, args=None, timeout_s=SERVICE_TIMEOUT_S):
        """The `values` of a successful service call. RosbridgeError when it fails or nothing answers."""
        call_id = f"call_{next(self._ids)}"
        self._send({"op": "call_service", "id": call_id, "service": service, "args": args or {}})

        async def wait():
            deadline = time.monotonic() + timeout_s
            while True:
                message = await self._read(deadline)
                if message is None:
                    raise RosbridgeError(f"no response from service {service} at {self.url} within {timeout_s:g} s")
                if message.get("op") == "service_response" and message.get("id") == call_id:
                    return message

        reply = self._loop.run_until_complete(wait())
        if reply.get("result") is not True:
            raise RosbridgeError(f"service {service} at {self.url} failed: {reply.get('values')!r}")
        return reply.get("values")

    def topics(self):
        """{topic: type} of the robot's domain, as /rosapi/topics reports it."""
        return topics_from_response(self.call_service("/rosapi/topics"))

    def collect(self, topic, msg_type, seconds, count=None):
        """[(monotonic receipt time, msg)] of `topic` over `seconds`, or until `count` messages arrived."""
        subscription = f"sub_{next(self._ids)}"
        self._send({"op": "subscribe", "id": subscription, "topic": topic, "type": msg_type})

        async def gather():
            deadline, received = time.monotonic() + seconds, []
            while count is None or len(received) < count:
                message = await self._read(deadline)
                if message is None:
                    break
                if message.get("op") == "publish" and message.get("topic") == topic:
                    received.append((time.monotonic(), message.get("msg")))
            return received

        try:
            return self._loop.run_until_complete(gather())
        finally:
            try:
                self._send({"op": "unsubscribe", "id": subscription, "topic": topic})
            except RosbridgeError:
                pass  # the connection is gone; the error that ended the collection is the one to report

    def publish(self, topic, msg_type, msg):
        """Publish one message; the topic is advertised the first time."""
        if topic not in self._advertised:
            self._send({"op": "advertise", "topic": topic, "type": msg_type})
            self._advertised = self._advertised | {topic}
        self._send({"op": "publish", "topic": topic, "msg": msg})

    def close(self):
        if self._connection is None:
            return
        connection, self._connection = self._connection, None

        async def shut():
            connection.close()
            await self._asyncio.sleep(0.05)  # let the close frame leave

        self._loop.run_until_complete(shut())
        self._loop.close()


# ------------------------------------------------------------------------------------- message handling


def topics_from_response(values):
    """{topic: type} from the values of /rosapi/topics. RosbridgeError for any other shape."""
    topics = values.get("topics") if isinstance(values, dict) else None
    types = values.get("types") if isinstance(values, dict) else None
    ok = (isinstance(topics, list) and isinstance(types, list) and len(topics) == len(types)
          and all(isinstance(item, str) for item in topics + types))
    if not ok:
        raise RosbridgeError(f"/rosapi/topics answered outside its type: {values!r:.200}")
    return dict(zip(topics, types))


def scan_summary(received):
    """Count, rate, frame id and range statistics of collected LaserScan messages (rosbridge JSON).

    rosbridge writes inf and NaN as null, so "finite" counts the ranges that are numbers. rate_hz is None
    with fewer than two messages. ProbeError when the last message has no ranges list.
    """
    if not received:
        return {"count": 0, "rate_hz": None, "frame_id": None, "ranges": 0, "finite": 0}
    times, last = [t for t, _ in received], received[-1][1]
    ranges = last.get("ranges") if isinstance(last, dict) else None
    if not isinstance(ranges, list):
        raise ProbeError(f"the last LaserScan message has no ranges list: {last!r:.120}")
    finite = sum(1 for value in ranges if isinstance(value, (int, float)) and not isinstance(value, bool)
                 and math.isfinite(value))
    span = times[-1] - times[0]
    rate = (len(times) - 1) / span if len(times) >= 2 and span > 0 else None
    return {"count": len(received), "rate_hz": rate, "frame_id": last.get("header", {}).get("frame_id"),
            "ranges": len(ranges), "finite": finite}


def image_pixels(msg):
    """(summary dict, raw bytes) of one Image message (rosbridge JSON: data is base64).

    ProbeError when a field is missing or mistyped, the data is not base64, or len(data) != step * height.
    """
    if not isinstance(msg, dict):
        raise ProbeError(f"the Image message is not an object: {msg!r:.80}")
    fields = {key: msg.get(key) for key in ("width", "height", "step", "encoding", "data")}
    numbers_ok = all(isinstance(fields[key], int) and not isinstance(fields[key], bool) and fields[key] > 0
                     for key in ("width", "height", "step"))
    if not (numbers_ok and isinstance(fields["encoding"], str) and isinstance(fields["data"], str)):
        shown = {key: (value if key != "data" else type(value).__name__) for key, value in fields.items()}
        raise ProbeError(f"the Image message has missing or mistyped fields: {shown}")
    try:
        data = base64.b64decode(fields["data"], validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ProbeError(f"the Image data is not base64: {exc}") from exc
    if len(data) != fields["step"] * fields["height"]:
        raise ProbeError(f"the Image has len(data) {len(data)} but step * height is "
                         f"{fields['step']} * {fields['height']} = {fields['step'] * fields['height']}")
    summary = {"width": fields["width"], "height": fields["height"], "step": fields["step"],
               "encoding": fields["encoding"], "mean": sum(data) / len(data),
               "frame_id": msg.get("header", {}).get("frame_id")}
    return summary, data


def save_png(path, summary, data):
    """Write the frame as PNG. ProbeError for an encoding this tool cannot save or a step that does not fit."""
    import cv2
    import numpy as np

    channels = CHANNELS.get(summary["encoding"])
    if channels is None:
        raise ProbeError(f"cannot save encoding {summary['encoding']!r} as PNG (known: {', '.join(CHANNELS)})")
    if summary["step"] < channels * summary["width"]:
        raise ProbeError(f"step {summary['step']} is too small for {summary['width']} pixels of "
                         f"{summary['encoding']}")
    rows = np.frombuffer(data, dtype=np.uint8).reshape(summary["height"], summary["step"])
    pixels = rows[:, :channels * summary["width"]].reshape(summary["height"], summary["width"], channels)
    if summary["encoding"] == "rgb8":
        pixels = pixels[:, :, ::-1]  # cv2 writes BGR
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.ascontiguousarray(pixels)):
        raise ProbeError(f"cannot write {path}")


# ------------------------------------------------------------------------------------- the probe


def expected_topics(facts, robot):
    """({topic: type} the robot's facts say it serves, notes). An unknown fact is a note, never a default."""
    camera = {"camera.topic": robot.get("camera_topic"), "camera.type": robot.get("camera_type")}
    value = {key: (camera[key] if camera.get(key) is not None else facts.get(key, {}).get("value"))
             for pair in EXPECTED_GROUPS for key in pair}
    expected = {value[topic]: value[kind] for topic, kind in EXPECTED_GROUPS
                if value[topic] is not None and value[kind] is not None}
    notes = [f"{topic} is set but {kind} is unknown: its type is not checked" for topic, kind in EXPECTED_GROUPS
             if value[topic] is not None and value[kind] is None]
    if value["drive.cmd_topic"] is None:
        notes.append("drive.cmd_topic is unknown in the body facts: the command topic is not checked")
    debug = facts.get("drive.debug_topics", {}).get("value")
    return {**expected, **{topic: STRING_TYPE for topic in (debug or [])}}, notes


def _probe_scan(client, label, topic, seconds, say):
    summary = scan_summary(client.collect(topic, SCAN_TYPE, seconds))
    rate = "n/a" if summary["rate_hz"] is None else f"{summary['rate_hz']:.2f} Hz"
    say(f"{label}: scan {topic}: {summary['count']} messages in {seconds:g} s, {rate}, frame_id "
        f"{summary['frame_id']!r}, {summary['ranges']} ranges, {summary['finite']} finite in the last message")
    if summary["count"] < 2:
        return [f"{label}: {topic} delivered {summary['count']} messages in {seconds:g} s (needs at least 2)"]
    if summary["finite"] == 0:
        return [f"{label}: {topic} has no finite range in its last message"]
    return []


def _probe_image(client, label, topic, frame_dir, say):
    received = client.collect(topic, IMAGE_TYPE, IMAGE_TIMEOUT_S, count=1)
    if not received:
        return [f"{label}: {topic} delivered no frame in {IMAGE_TIMEOUT_S:g} s"]
    summary, data = image_pixels(received[0][1])
    path = Path(frame_dir) / f"{label.split()[0]}{topic.replace('/', '_')}.png"
    save_png(path, summary, data)
    say(f"{label}: image {topic}: saved {path} ({summary['width']}x{summary['height']}, {summary['encoding']}, "
        f"step {summary['step']}, frame_id {summary['frame_id']!r}, mean pixel value {summary['mean']:.1f})")
    return []


def probe_robot(label, url, expected, seconds, frame_dir, say, connect=RosbridgeClient):
    """Probe one robot's rosbridge; the list of problems (empty = everything delivered)."""
    say(f"{label}: connecting to {url}")
    try:
        client = connect(url)
    except RosbridgeError as exc:
        return [f"{label}: {exc}"]
    try:
        topics = client.topics()
        for name in sorted(topics):
            say(f"{label}: topic {name} [{topics[name]}]")
        problems = [f"{label}: expected topic {name} [{kind}] is "
                    + ("not on the graph" if name not in topics else f"there with type {topics[name]}")
                    for name, kind in sorted(expected.items()) if topics.get(name) != kind]
        for name in sorted(topic for topic, kind in topics.items() if kind == SCAN_TYPE):
            problems += _probe_scan(client, label, name, seconds, say)
        for name in sorted(topic for topic, kind in topics.items() if kind == IMAGE_TYPE):
            problems += _probe_image(client, label, name, frame_dir, say)
        return problems
    except (RosbridgeError, ProbeError) as exc:
        return [f"{label}: {exc}"]
    finally:
        client.close()


def _robots(root, environ, wanted):
    """(profile, robots to probe) from the active fleet file. Raises fleet.FleetError."""
    profile = fleet.resolve_profile(environ, Path(root) / ".env")
    data = fleet.load_fleet(Path(root) / f"fleet.{profile}.yaml")
    problems = fleet.validate_fleet(data, profile)
    if problems:
        raise fleet.FleetError(f"fleet.{profile}.yaml does not validate ({len(problems)} problems): "
                               + "; ".join(problems))
    known = [robot["id"] for robot in data["robots"]]
    unknown = [rid for rid in wanted if rid not in known]
    if unknown:
        raise fleet.FleetError(f"unknown robot id {unknown[0]!r} in fleet.{profile}.yaml (known: {', '.join(known)})")
    return profile, [robot for robot in data["robots"] if not wanted or robot["id"] in wanted]


def _probe_fleet_robot(root, profile, robot, args, say, connect):
    evidence = "sim" if robot.get("sim", False) else fleet.evidence_of(robot)  # a sim robot: neither class
    label = f"{robot['id']} ({evidence})"
    if robot.get("placeholder", False):
        return [f"{label}: is a placeholder in fleet.{profile}.yaml (no ip yet); fill it before probing"]
    try:
        facts = body.resolve(Path(root) / "robots", robot["id"], profile)
    except body.BodyError as exc:
        return [f"{label}: {exc}"]
    expected, notes = expected_topics(facts, robot)
    for note in notes:
        say(f"{label}: note: {note}")
    # Both profiles: the robot's rosbridge runs on this machine (laptop: scripts/emulators_up.sh / sim_up.sh;
    # desktop: scripts/car_bridges_up.sh, in the car's domain). Nothing runs on a real car (rule 4).
    url = f"ws://127.0.0.1:{robot['rosbridge_port']}"
    return probe_robot(label, url, expected, args.seconds, args.frame_dir, say, connect)


def _seconds(text):
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--seconds must be a number, got {text!r}") from None
    if not 1 <= value <= 120:
        raise argparse.ArgumentTypeError(f"--seconds must be 1..120, got {text}")
    return value


def main(argv=None, environ=None, connect=RosbridgeClient):
    parser = argparse.ArgumentParser(prog="rosbridge_probe.py",
                                     description="Probe every robot of the active fleet through its rosbridge.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help="repo root (fleet files, robots/, .env)")
    parser.add_argument("--robot", action="append", default=[], metavar="ID", help="probe only this robot")
    parser.add_argument("--seconds", type=_seconds, default=DEFAULT_SECONDS, help="scan subscription window")
    parser.add_argument("--frame-dir", default=None, help=f"where frames are saved (default {DEFAULT_FRAME_DIR})")
    args = parser.parse_args(argv)
    args.frame_dir = Path(args.root) / DEFAULT_FRAME_DIR if args.frame_dir is None else Path(args.frame_dir)
    environ = os.environ if environ is None else environ

    def say(text):
        print(f"[probe] {text}", flush=True)

    try:
        profile, robots = _robots(args.root, environ, args.robot)
    except fleet.FleetError as exc:
        say(f"{exc}")
        print("ROSBRIDGE PROBE: FAIL")
        return 1
    say(f"profile {profile}: {len(robots)} robots, scan window {args.seconds:g} s, frames under {args.frame_dir}")
    problems = [problem for robot in robots
                for problem in _probe_fleet_robot(args.root, profile, robot, args, say, connect)]
    for problem in problems:
        say(f"PROBLEM: {problem}")
    print("ROSBRIDGE PROBE: PASS" if not problems else f"ROSBRIDGE PROBE: FAIL ({len(problems)} problems)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
