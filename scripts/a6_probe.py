#!/usr/bin/env python3
"""The A6 laptop self-check probe of a car's nav stack, run in the car's domain (ROS_DOMAIN_ID = the car's).
A test harness: it reads emulator truth (scripts/emu_ctl.py), which no agent ever does. scripts/a6_checks.py judges
what it writes.

    a6_probe.py tf --seconds S --out FILE         every TF link (rate, static or not), the /odom and /map rates and
                                                  the map -> laser lookup
    a6_probe.py loop --out FILE --png FILE        the timed_move loop through the guard (fwd, spin, back, spin2),
                                                  SLAM's map pose vs truth at each stop, then the map as a PNG with
                                                  the map-pose trajectory drawn on it
    a6_probe.py goto X Y YAW [--out FILE]         one NavigateToPose goal straight to Nav2 (teaching only: it puts the
                                                  car where a place is then taught), then the truth at rest
    a6_probe.py watch --seconds S --out FILE      JSONL of /hive/guard_state, Nav2's navigate_to_pose goal statuses and
                                                  the truth at --hz, each stamped with the wall time it arrived
    a6_probe.py fence --out FILE                  the car's AgenticROS client runs nav_goal at the current map pose
                                                  (the positive control) and at --x --y (outside workspaceLimits)

Exit status: 0 done (goto: Nav2 SUCCEEDED), 1 failed, 2 usage.
"""
import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
EMU_CTL = HERE / "emu_ctl.py"
CAR = "lidar_01"  # isolation-ok: the A6 probes watch emulated lidar_01
MAP, BASE = "map", "base_footprint"
LASER = "laser"
# the loop: (label, v m/s, w rad/s, seconds); from the start mark (0.55, 1.5) facing +x the guard's caps make
# 12 s go 1.49 m (2026-11-22), so 14 s reaches x ~ 2.3 (north of post_1) and comes back
LEGS = (("fwd", 0.2, 0.0, 14.0), ("spin", 0.0, 1.0, 4.3), ("back", 0.2, 0.0, 14.0), ("spin2", 0.0, 1.0, 4.3))
TIMED_CHUNK_S = 2.5  # one /hive/cmd_vel_timed command at most this long; the next one follows before it ends
SETTLE_S = 1.5
PATH_PERIOD_S = 0.25
OCCUPIED_AT = 65  # OccupancyGrid: -1 unknown, >= 65 occupied (map_saver's occupied_thresh), else free
UNKNOWN_RGB, FREE_RGB, OCCUPIED_RGB, PATH_RGB, START_RGB = (150, 150, 150), (255, 255, 255), (0, 0, 0), \
    (220, 30, 30), (30, 160, 30)
PNG_SCALE = 4
_NUM = r"([-+]?\d+(?:\.\d+)?)"
_CAR_RE = r"{car} x={n} y={n} yaw={n} vl={n} vr={n} pwm=\S+ blocked=([01])"


# ------------------------------------------------------------------------------------------- pure helpers


def truth_event(line, car, ts):
    """{"src": "truth", ...} of one `emu_ctl.py watch` line for the car, else None."""
    head = re.match(rf"emulated truth t={_NUM} \|", line)
    m = re.search(_CAR_RE.format(car=re.escape(car), n=_NUM), line)
    if head is None or m is None:
        return None
    x, y, yaw, vl, vr = (float(v) for v in m.groups()[:5])
    return {"src": "truth", "ts": ts, "t": float(head.group(1)), "x": x, "y": y, "yaw": yaw, "vl": vl, "vr": vr,
            "blocked": m.group(6) == "1"}


def grid_counts(data):
    counts = {"unknown": 0, "free": 0, "occupied": 0}
    for v in data:
        counts["unknown" if v < 0 else "occupied" if v >= OCCUPIED_AT else "free"] += 1
    return counts


def map_rows(data, width, height, scale=PNG_SCALE, marks=()):
    """RGB rows, top row first (north up), of an OccupancyGrid's data (row 0 = the grid's bottom), each cell scale x
    scale pixels; marks are (column, row, rgb) cells drawn over it."""
    color = [UNKNOWN_RGB if v < 0 else OCCUPIED_RGB if v >= OCCUPIED_AT else FREE_RGB for v in data]
    for cx, cy, rgb in marks:
        if 0 <= cx < width and 0 <= cy < height:
            color[cy * width + cx] = rgb
    rows = []
    for gy in range(height - 1, -1, -1):
        row = [color[gy * width + gx] for gx in range(width) for _ in range(scale)]
        rows.extend([row] * scale)
    return rows


def png_bytes(rows):
    """An 8-bit RGB PNG of rows of (r, g, b)."""
    height, width = len(rows), len(rows[0]) if rows else 0
    if not height or not width or any(len(r) != width for r in rows):
        raise ValueError("the image rows are empty or ragged")
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in rows)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def rate(stamps):
    """Messages per second over the span of the arrival times (0 with fewer than two)."""
    if len(stamps) < 2 or stamps[-1] <= stamps[0]:
        return 0.0
    return round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 1)


def tf_links(records):
    """The links of (kind tf | tf_static, parent, child, arrival time) records; a link seen on /tf is dynamic."""
    dynamic, static = {}, {}
    for kind, parent, child, ts in records:
        key = (parent.lstrip("/"), child.lstrip("/"))
        (dynamic if kind == "tf" else static).setdefault(key, []).append(ts)
    out = []
    for key in sorted(set(dynamic) | set(static)):
        stamps = sorted(dynamic.get(key) or [])
        if stamps:
            out.append({"parent": key[0], "child": key[1], "static": False, "count": len(stamps), "hz": rate(stamps)})
        else:
            out.append({"parent": key[0], "child": key[1], "static": True, "count": len(static[key]), "hz": None})
    return out


def goal_id(uuid):
    return bytes(uuid).hex()


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


# ------------------------------------------------------------------------------------------- truth and ROS


def truth(car=CAR):
    """The car's emulator truth {x, y, yaw, vl, vr, blocked, t} (scripts/emu_ctl.py truth: a test harness read).

    t is the emulator's simulated time: against the wall clock it shows a stall the world did not catch up.
    """
    out = subprocess.run([sys.executable, str(EMU_CTL), "truth"], capture_output=True, text=True, timeout=15)
    lines = out.stdout.strip().splitlines()
    if out.returncode != 0 or not lines:
        raise RuntimeError(f"emu_ctl.py truth: {out.stderr.strip()[-200:] or 'no output'}")
    doc = json.loads(lines[-1])
    state = (doc.get("result") or doc)["cars"][car]
    return {"x": round(state["x"], 4), "y": round(state["y"], 4), "yaw": round(state["yaw"], 4),
            "vl": state.get("v_left"), "vr": state.get("v_right"), "blocked": bool(state.get("blocked")),
            "t": (doc.get("result") or doc).get("t")}


class Ros:
    """One rclpy node in the car's domain, with a TF buffer."""

    def __init__(self, name):
        import rclpy
        import tf2_ros
        from rclpy.duration import Duration

        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node(f"{name}_{os.getpid()}")
        self.buf = tf2_ros.Buffer(cache_time=Duration(seconds=30))
        self.listener = tf2_ros.TransformListener(self.buf, self.node)

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def pose(self, parent, child=BASE):
        """{x, y, yaw, age_s} of the latest parent -> child transform, or {error}."""
        from rclpy.time import Time

        try:
            t = self.buf.lookup_transform(parent, child, Time())
        except Exception as exc:  # noqa: BLE001 - tf2 raises several kinds; each is evidence
            return {"error": str(exc)[:160]}
        tr = t.transform
        age = (self.node.get_clock().now() - Time.from_msg(t.header.stamp)).nanoseconds / 1e9
        return {"x": round(tr.translation.x, 4), "y": round(tr.translation.y, 4), "yaw": round(yaw_of(tr.rotation), 4),
                "age_s": round(age, 3)}

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()


def _latched():
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

    return QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)


def _write(path, doc):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------- commands


def cmd_tf(args):
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from tf2_msgs.msg import TFMessage

    ros = Ros("a6_probe_tf")
    records, stamps = [], {"/odom": [], "/map": []}

    def on_tf(kind):
        return lambda m: records.extend((kind, t.header.frame_id, t.child_frame_id, time.time()) for t in m.transforms)

    node = ros.node
    node.create_subscription(TFMessage, "/tf", on_tf("tf"), 100)
    node.create_subscription(TFMessage, "/tf_static", on_tf("tf_static"),
                             QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                        reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(Odometry, "/odom", lambda m: stamps["/odom"].append(time.time()), qos_profile_sensor_data)
    node.create_subscription(OccupancyGrid, "/map", lambda m: stamps["/map"].append(time.time()), _latched())
    try:
        ros.spin_for(args.seconds)
        chain = ros.pose(MAP, args.laser)
    finally:
        ros.close()
    doc = {"seconds": args.seconds, "links": tf_links(records),
           "topics": {t: {"count": len(s), "hz": rate(s)} for t, s in stamps.items()},
           "chain": {"from": MAP, "to": args.laser, "ok": "error" not in chain, "error": chain.get("error", ""),
                     "pose": None if "error" in chain else chain}}
    _write(args.out, doc)
    for link in doc["links"]:
        print(f"tf {link['parent']} -> {link['child']}: {'static' if link['static'] else link['hz']} "
              f"({link['count']})")
    print(f"topics {doc['topics']}; chain {doc['chain']}")
    return 0


def cmd_loop(args):
    from nav_msgs.msg import OccupancyGrid
    from std_msgs.msg import String

    ros = Ros("a6_probe_loop")
    grid, path, samples = {}, [], []
    ros.node.create_subscription(OccupancyGrid, "/map", lambda m: grid.__setitem__("msg", m), _latched())
    pub = ros.node.create_publisher(String, "/hive/cmd_vel_timed", 10)
    seq = [int(time.time())]

    def record_path():
        p = ros.pose(MAP)
        if "x" in p:
            path.append((p["x"], p["y"]))

    ros.node.create_timer(PATH_PERIOD_S, record_path)

    def sample(label):
        ros.spin_for(SETTLE_S)
        rec = {"label": label, "ts": time.time(), "map": ros.pose(MAP), "odom": ros.pose("odom"), "truth": truth()}
        samples.append(rec)
        print(json.dumps(rec), flush=True)

    def timed(v, w, seconds):
        while seconds > 1e-6:
            chunk = min(seconds, TIMED_CHUNK_S)
            seq[0] += 1
            pub.publish(String(data=json.dumps({"v": v, "w": w, "duration_s": chunk, "seq": seq[0]})))
            ros.spin_for(chunk - 0.1 if seconds > chunk else chunk)
            seconds -= chunk

    try:
        ros.spin_for(3.0)
        sample("start")
        for label, v, w, seconds in LEGS:
            timed(v, w, seconds)
            sample(label)
        ros.spin_for(2.0)  # one more map update after the last stop
    finally:
        msg = grid.get("msg")
        ros.close()
    doc = {"legs": [list(leg) for leg in LEGS], "samples": samples, "path": [[round(x, 3), round(y, 3)] for x, y in path]}
    if msg is None:
        doc["map"] = {"png": None, "error": "no /map message"}
    else:
        info = msg.info
        res, ox, oy = info.resolution, info.origin.position.x, info.origin.position.y

        def cell(x, y):
            return int(math.floor((x - ox) / res)), int(math.floor((y - oy) / res))

        marks = [(*cell(x, y), PATH_RGB) for x, y in path]
        if samples and "x" in samples[0]["map"]:
            marks.append((*cell(samples[0]["map"]["x"], samples[0]["map"]["y"]), START_RGB))
        data = list(msg.data)
        Path(args.png).parent.mkdir(parents=True, exist_ok=True)
        Path(args.png).write_bytes(png_bytes(map_rows(data, info.width, info.height, PNG_SCALE, marks)))
        doc["map"] = {"png": str(args.png), "width": info.width, "height": info.height, "resolution": round(res, 4),
                      "origin": [round(ox, 3), round(oy, 3)], "scale": PNG_SCALE, **grid_counts(data)}
    _write(args.out, doc)
    print(f"map {doc['map']}")
    return 0


def cmd_goto(args):
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient

    ros = Ros("a6_probe_goto")
    try:
        client = ActionClient(ros.node, NavigateToPose, "/navigate_to_pose")
        if not client.wait_for_server(timeout_sec=10.0):
            print("goto: /navigate_to_pose has no server")
            return 1
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP
        goal.pose.pose.position.x, goal.pose.pose.position.y = args.x, args.y
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(args.yaw / 2), math.cos(args.yaw / 2)
        started = time.monotonic()
        sent = client.send_goal_async(goal)
        ros.rclpy.spin_until_future_complete(ros.node, sent, timeout_sec=10.0)
        handle = sent.result() if sent.done() else None
        if handle is None or not handle.accepted:
            print("goto: Nav2 did not accept the goal")
            return 1
        result = handle.get_result_async()
        ros.rclpy.spin_until_future_complete(ros.node, result, timeout_sec=args.timeout)
        status = result.result().status if result.done() and result.result() else None
        seconds = round(time.monotonic() - started, 1)
        ros.spin_for(SETTLE_S)
        doc = {"goal": {"x": args.x, "y": args.y, "yaw": args.yaw}, "status": status, "seconds": seconds,
               "map": ros.pose(MAP), "truth": truth()}
    finally:
        ros.close()
    if args.out:
        _write(args.out, doc)
    print(f"goto {json.dumps(doc)}")
    return 0 if status == 4 else 1  # action_msgs/GoalStatus SUCCEEDED


def cmd_watch(args):
    from action_msgs.msg import GoalStatusArray
    from rclpy.qos import qos_profile_action_status_default
    from std_msgs.msg import String

    events = []
    proc = subprocess.Popen([sys.executable, "-u", str(EMU_CTL), "watch", "--seconds", f"{args.seconds + 5:g}",
                             "--hz", f"{args.hz:g}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def read_truth():
        for line in proc.stdout:
            event = truth_event(line, args.car, time.time())
            if event is not None:
                events.append(event)

    reader = threading.Thread(target=read_truth, daemon=True)
    reader.start()

    def on_guard(msg):
        try:
            mode = json.loads(msg.data).get("mode")
        except (ValueError, AttributeError):
            mode = None
        events.append({"src": "guard", "ts": time.time(), "mode": mode})

    def on_status(msg):
        events.append({"src": "nav2", "ts": time.time(),
                       "goals": [{"id": goal_id(s.goal_info.goal_id.uuid), "status": int(s.status)}
                                 for s in msg.status_list]})

    ros = Ros("a6_probe_watch")
    ros.node.create_subscription(String, "/hive/guard_state", on_guard, 50)
    ros.node.create_subscription(GoalStatusArray, "/navigate_to_pose/_action/status", on_status,
                                 qos_profile_action_status_default)
    try:
        ros.spin_for(args.seconds)
    finally:
        ros.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    out = sorted(list(events), key=lambda e: e["ts"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(e) + "\n" for e in out), encoding="utf-8")
    counts = {src: sum(1 for e in out if e["src"] == src) for src in ("guard", "nav2", "truth")}
    print(f"watch {args.seconds:g} s: {counts}")
    return 0 if all(counts.values()) else 1


def cmd_fence(args):
    import asyncio

    import fleet
    from hive_agent.act import agenticros as ar
    from hive_agent.body import load_body
    from hive_agent.core.instance import default_car_factory
    from hive_agent.skills.base import map_pose

    profile = fleet.resolve_profile(os.environ, ROOT / ".env")
    config = json.loads((ROOT / "agenticros" / "configs" / profile / f"{args.car}.json").read_text(encoding="utf-8"))
    robot = next(r for r in config["robots"] if r["id"] == args.car)
    limits = robot["safety"]["workspaceLimits"]
    ros = Ros("a6_probe_fence")
    try:
        ros.spin_for(2.0)
        here = ros.pose(MAP)
    finally:
        ros.close()
    if "error" in here:
        print(f"fence: no map pose ({here['error']})")
        return 1
    body = load_body(ROOT / "robots", args.car, profile)
    log_dir = Path(args.out).parent
    log_dir.mkdir(parents=True, exist_ok=True)

    async def one(client, tag, x, y, yaw):
        goal = {"x": x, "y": y, "yaw": yaw}
        t0 = time.time()
        try:
            _, result = await client.mission(
                [{"id": "nav", "capability": "nav_goal", "inputs": {"goal": {"pose": map_pose(x, y, yaw)}}}],
                name=f"a6 fence {tag}", mission_id=f"a6fence_{tag}_{int(t0 * 1000)}", timeout_s=args.timeout)
            mstep = next((s for s in result.steps if isinstance(s, dict) and s.get("id") == "nav"), {})
            said = [mstep.get("error"), mstep.get("message"), result.summary]
            status, error = result.status, " | ".join(str(t) for t in said if t)
        except ar.AgenticRosError as exc:
            status, error = "exception", str(exc)
        return {"goal": goal, "t0": t0, "t1": time.time(), "status": status, "error": error[:600]}

    async def run():
        async with default_car_factory(ROOT, args.car, profile, body, log_dir, os.environ)() as client:
            control = await one(client, "control", here["x"], here["y"], here["yaw"])
            await asyncio.sleep(2.0)
            outside = await one(client, "outside", args.x, args.y, 0.0)
            return control, outside

    control, outside = asyncio.run(run())
    doc = {"car": args.car, "profile": profile, "limits": limits, "control": control, "outside": outside}
    _write(args.out, doc)
    print(f"fence {json.dumps(doc)}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a6_probe.py", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tf")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--laser", default=LASER)
    p.add_argument("--out", required=True)
    p = sub.add_parser("loop")
    p.add_argument("--out", required=True)
    p.add_argument("--png", required=True)
    p = sub.add_parser("goto")
    for name in ("x", "y", "yaw"):
        p.add_argument(name, type=float)
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--out")
    p = sub.add_parser("watch")
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--hz", type=float, default=20.0)
    p.add_argument("--car", default=CAR)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fence")
    p.add_argument("--car", default=CAR)
    p.add_argument("--x", type=float, default=4.6)
    p.add_argument("--y", type=float, default=1.5)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return {"tf": cmd_tf, "loop": cmd_loop, "goto": cmd_goto, "watch": cmd_watch, "fence": cmd_fence}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
