#!/usr/bin/env python3
"""The A10 laptop self-check probe of a tracked car (docs/TRACKING.md), run in one car's domain (ROS_DOMAIN_ID).
A test harness: it reads emulator truth and moves emulated cars with set_pose (scripts/emu_ctl.py), which no agent
ever does. scripts/a10_checks.py judges what it writes.

    a10_probe.py watch --seconds S --out FILE --car ID [--car ID]... [--legs V,W,S ...] [--lead S] [--until F]
                       [--set-pose CAR,X,Y,YAW@T ...]
        tracked domain: JSONL of /hive/robot_pose (with its header stamp), /hive/localization_state,
        /hive/track_state, /hive/guard_state, /cmd_vel, Nav2's goal statuses (as a6_probe.py watch records them,
        so scripts/a6_checks.py cancel judges a cancel here too) and the truth of every --car, each stamped with the wall
        time it arrived. --legs: timed moves through the guard's /hive/cmd_vel_timed (never /cmd_vel), one after
        the other from --lead s into the watch. --set-pose: emu_ctl.py set-pose at T s into the watch (test setup:
        a decoy appears). Both are events of the file too.
    a10_probe.py goto X Y YAW --car ID [--timeout S] [--out FILE]
        one NavigateToPose goal straight to the car's Nav2 (teaching only: it puts the car where a place is then
        taught), then the map pose (TF map -> base_footprint) and the car's truth at rest
    a10_probe.py wait-loc --ok true|false --timeout S
        tracked domain: wait until /hive/localization_state shows ok as asked; prints the last state
    a10_probe.py route-window --route ID [--margin-deg D] [--range-margin M] [--zone-buffer M]
        observer domain: the scan-frame bearing and distance window that covers the route (observer_place's path:
        the waypoints, then the approach to the `to` zone's centre) from where the laser stands now (TF map ->
        laser), printed as `--bearing FROM TO --distance MIN MAX` for `hive-agent teach route`. Only the corridor
        between the route's `from` and `to` zones is covered: samples within --zone-buffer (default 0.3 m) of
        either zone are left out, since the carrier waits there (a car in its own start zone would make the
        baseline unstable or read as an obstacle on its route)

Exit status: 0 done (goto: Nav2 SUCCEEDED; wait-loc: seen), 1 failed, 2 usage.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
if str(ROOT / "hive_agent") not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, str(ROOT / "hive_agent"))
import a6_probe  # noqa: E402
import observer_place  # noqa: E402
from hive_agent.act.agenticros import SeqSource  # noqa: E402

EMU_CTL = HERE / "emu_ctl.py"
MAP, BASE, LASER = "map", "base_footprint", "laser"
TIMED_TOPIC = "/hive/cmd_vel_timed"
TIMED_CHUNK_S = 2.5  # one timed command at most this long (the guard's timed input takes up to 3 s)
SETTLE_S = 1.5
MIN_RANGE_M = 0.3  # route-window never starts closer than this (the observer's own body)
WALL_MARGIN_S = 5.0  # the truth stream runs this much longer than the watch
SET_POSE_TIMEOUT_S = 15.0
TRUTH_START_S = 15.0  # the watch waits this long for its first truth sample before it subscribes to anything


# ------------------------------------------------------------------------------------------- pure helpers


def leg_seqs():
    """The seq source for the probe's timed legs: the instance's own (wall-clock milliseconds). The guard refuses a seq
    below the last one it accepted (stale_seq), and the instance's safety-stop zero after a failed or canceled goal
    leaves a wall-ms seq there; a leg seq from any smaller base (seconds, or ms mod 1e9) is then refused (pilot s112)."""
    return SeqSource()


def parse_legs(texts):
    """[(v, w, seconds)] of "V,W,S" texts. Raises ValueError."""
    legs = []
    for text in texts or ():
        parts = text.split(",")
        if len(parts) != 3:
            raise ValueError(f"a leg is V,W,S, got {text!r}")
        v, w, s = (float(p) for p in parts)
        if not all(math.isfinite(x) for x in (v, w, s)) or s <= 0:
            raise ValueError(f"a leg needs finite V and W and S > 0, got {text!r}")
        legs.append((v, w, s))
    return legs


def parse_set_pose(texts):
    """[(t, car, x, y, yaw)] of "CAR,X,Y,YAW@T" texts, sorted by t. Raises ValueError."""
    out = []
    for text in texts or ():
        pose, sep, at = text.partition("@")
        parts = pose.split(",")
        if not sep or len(parts) != 4 or not parts[0]:
            raise ValueError(f"a set-pose is CAR,X,Y,YAW@T, got {text!r}")
        x, y, yaw, t = (float(p) for p in (*parts[1:], at))
        if not all(math.isfinite(v) for v in (x, y, yaw, t)) or t < 0:
            raise ValueError(f"a set-pose needs finite numbers and T >= 0, got {text!r}")
        out.append((t, parts[0], x, y, yaw))
    return sorted(out)


def chunks(legs, chunk_s=TIMED_CHUNK_S):
    """[(start_s, v, w, duration_s)]: the legs cut into timed commands of at most chunk_s, back to back."""
    out, t = [], 0.0
    for v, w, seconds in legs:
        left = seconds
        while left > 1e-6:
            d = min(left, chunk_s)
            out.append((round(t, 6), v, w, d))
            t += d
            left -= d
    return out


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def between_zones(points, rects, buffer_m):
    """The points (in order, as a new list) farther than buffer_m from every rect (x0, y0, x1, y1).

    Raises ValueError for a negative buffer or when fewer than two points are left (no corridor between the zones).
    """
    if buffer_m < 0.0:
        raise ValueError(f"zone buffer {buffer_m} m is negative")

    def gap(x, y, rect):
        x0, y0, x1, y1 = rect
        return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))

    kept = [(float(x), float(y)) for x, y in points if all(gap(x, y, r) > buffer_m for r in rects)]
    if len(kept) < 2:
        raise ValueError(f"{len(kept)} route sample(s) left between the zones and their {buffer_m:g} m buffer")
    return kept


def route_window(points, laser, margin_deg=10.0, range_margin=0.3, min_range=MIN_RANGE_M):
    """(bearing_from, bearing_to, distance_min, distance_max) in the laser's frame that holds every point.

    The bearings are the shortest arc that holds every point's bearing (wrapping through +-180 when from > to, as
    teach route reads it), widened by margin_deg each side; the distances the points' range widened by
    range_margin, never below min_range. Raises ValueError when the arc would close the circle.
    """
    lx, ly, lyaw = laser
    pts = [(float(x), float(y)) for x, y in points]
    if not pts:
        raise ValueError("no points")
    bearings = sorted(_wrap_deg(math.degrees(math.atan2(y - ly, x - lx) - lyaw)) for x, y in pts)
    n = len(bearings)
    gaps = [((bearings[(i + 1) % n] + (360.0 if i == n - 1 else 0.0)) - bearings[i], i) for i in range(n)]
    gap, k = max(gaps)
    width = 360.0 - gap
    if width + 2 * margin_deg >= 360.0:
        raise ValueError(f"the route spans {width:.1f} deg around the laser: no window holds it")
    start, end = bearings[(k + 1) % n], bearings[k]
    ranges = [math.hypot(x - lx, y - ly) for x, y in pts]
    return (round(_wrap_deg(start - margin_deg), 1), round(_wrap_deg(end + margin_deg), 1),
            round(max(min_range, min(ranges) - range_margin), 2), round(max(ranges) + range_margin, 2))


# ------------------------------------------------------------------------------------------- ROS


def _string_json(msg):
    try:
        doc = json.loads(msg.data)
    except (ValueError, AttributeError):
        return {"raw": str(getattr(msg, "data", ""))[:200]}
    return doc if isinstance(doc, dict) else {"raw": doc}


def watch_done(elapsed_s, seconds, until):
    """The watch ends after `seconds`, or earlier once the file `until` exists (None: no such file)."""
    return elapsed_s >= seconds or (until is not None and Path(until).exists())


def start_set_pose(what, add, runner=subprocess.run):
    """emu_ctl.py set-pose (car, x, y, yaw) in a thread of its own; add() gets a set_pose event with when it was sent
    and when it returned. Run in the watch's spin loop, it held the ROS callbacks ~0.6 s (pilot 12), so their receive
    times came late."""
    car, x, y, yaw = what

    def run():
        sent = time.time()
        try:
            out = runner([sys.executable, str(EMU_CTL), "set-pose", car, f"{x:g}", f"{y:g}", f"{yaw:g}"],
                         capture_output=True, text=True, timeout=SET_POSE_TIMEOUT_S)
            rc, text = out.returncode, (out.stdout.strip() or out.stderr.strip())[-160:]
        except subprocess.TimeoutExpired:
            rc, text = None, f"timeout after {SET_POSE_TIMEOUT_S:g} s"
        add({"src": "set_pose", "ts": time.time(), "sent_ts": sent, "car": car, "x": x, "y": y, "yaw": yaw,
             "rc": rc, "out": text})

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def start_truth(cmd, cars, add, timeout_s, popen=subprocess.Popen):
    """Start the emulator's truth stream (`cmd`, an `emu_ctl.py watch`) and a thread that add()s each truth sample of
    the cars; return (proc, ok) once the first sample is recorded, ok False after timeout_s. The watch subscribes to
    the car's topics only after this, so its first pose never comes before its first truth sample (gated run 1: in
    every watch the first pose did, by 0.01-0.15 s, and one more than 0.1 s outside the truth is unmatched)."""
    proc = popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    first = threading.Event()

    def read_truth():
        for line in proc.stdout:
            ts = time.time()
            for car in cars:
                event = a6_probe.truth_event(line, car, ts)
                if event is not None:
                    event["car"] = car
                    add(event)
                    first.set()

    threading.Thread(target=read_truth, daemon=True).start()
    return proc, first.wait(timeout_s)

def cmd_watch(args):
    from action_msgs.msg import GoalStatusArray
    from geometry_msgs.msg import PoseStamped, Twist
    from rclpy.qos import qos_profile_action_status_default
    from std_msgs.msg import String

    try:
        legs, poses = parse_legs(args.legs), parse_set_pose(args.set_pose)
    except ValueError as exc:
        print(f"watch: {exc}", file=sys.stderr)
        return 2
    events, lock = [], threading.Lock()

    def add(event):
        with lock:
            events.append(event)

    proc, ok = start_truth([sys.executable, "-u", str(EMU_CTL), "watch", "--seconds",
                            f"{args.seconds + WALL_MARGIN_S + TRUTH_START_S:g}", "--hz", f"{args.hz:g}"],
                           args.car, add, TRUTH_START_S)
    if not ok:
        proc.terminate()
        print(f"watch: no truth of {', '.join(args.car)} within {TRUTH_START_S:g} s", file=sys.stderr)
        return 1
    ros = a6_probe.Ros("a10_probe_watch")
    node = ros.node

    def on_pose(m):
        add({"src": "pose", "ts": time.time(), "stamp": m.header.stamp.sec + m.header.stamp.nanosec * 1e-9,
             "frame": m.header.frame_id, "x": round(m.pose.position.x, 4), "y": round(m.pose.position.y, 4),
             "yaw": round(a6_probe.yaw_of(m.pose.orientation), 4)})

    node.create_subscription(PoseStamped, "/hive/robot_pose", on_pose, 50)
    node.create_subscription(String, "/hive/localization_state",
                             lambda m: add({"src": "loc", "ts": time.time(), **_string_json(m)}), 50)
    node.create_subscription(String, "/hive/track_state",
                             lambda m: add({"src": "track", "ts": time.time(), **_string_json(m)}), 50)
    node.create_subscription(String, "/hive/guard_state",
                             lambda m: add({"src": "guard", "ts": time.time(), "mode": _string_json(m).get("mode")}), 50)
    node.create_subscription(Twist, "/cmd_vel", lambda m: add({"src": "cmd", "ts": time.time(), "v": round(m.linear.x, 4),
                                                              "w": round(m.angular.z, 4)}), 50)
    node.create_subscription(GoalStatusArray, "/navigate_to_pose/_action/status", lambda m: add(
        {"src": "nav2", "ts": time.time(), "goals": [{"id": a6_probe.goal_id(s.goal_info.goal_id.uuid),
                                                     "status": int(s.status)} for s in m.status_list]}),
        qos_profile_action_status_default)
    pub = node.create_publisher(String, TIMED_TOPIC, 10)
    plan = [(args.lead + s, "leg", (v, w, d)) for s, v, w, d in chunks(legs)]
    plan += [(t, "set_pose", (car, x, y, yaw)) for t, car, x, y, yaw in poses]
    plan.sort(key=lambda p: p[0])
    seqs = leg_seqs()
    setters = []
    started = time.monotonic()
    try:
        while not watch_done(time.monotonic() - started, args.seconds, args.until):
            now = time.monotonic() - started
            # a chunk goes out 0.1 s before the previous one ends, so the guard never stops between them
            while plan and plan[0][0] - (0.1 if plan[0][1] == "leg" else 0.0) <= now:
                _, kind, what = plan.pop(0)
                if kind == "leg":
                    seq = seqs.next()
                    v, w, d = what
                    pub.publish(String(data=json.dumps({"v": v, "w": w, "duration_s": d, "seq": seq})))
                    add({"src": "leg", "ts": time.time(), "v": v, "w": w, "duration_s": d, "seq": seq})
                else:
                    setters.append(start_set_pose(what, add))
            ros.rclpy.spin_once(node, timeout_sec=0.02)
    finally:
        for thread in setters:
            thread.join(timeout=SET_POSE_TIMEOUT_S + 1)
        ros.close()
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    with lock:
        out = sorted(events, key=lambda e: e["ts"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(e) + "\n" for e in out), encoding="utf-8")
    counts = {src: sum(1 for e in out if e["src"] == src)
              for src in ("pose", "loc", "track", "guard", "cmd", "nav2", "truth", "leg", "set_pose")}
    print(f"watch {args.seconds:g} s: {counts}")
    bad = [e for e in out if e["src"] == "set_pose" and e["rc"] != 0]
    return 0 if counts["truth"] and counts["loc"] and not bad else 1


def cmd_goto(args):
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient

    ros = a6_probe.Ros("a10_probe_goto")
    status, doc = None, {}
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
               "map": ros.pose(MAP), "truth": a6_probe.truth(args.car), "car": args.car}
    finally:
        ros.close()
    if args.out:
        a6_probe._write(args.out, doc)
    print(f"goto {json.dumps(doc)}")
    return 0 if status == 4 else 1  # action_msgs/GoalStatus SUCCEEDED


def cmd_wait_loc(args):
    from std_msgs.msg import String

    want = args.ok == "true"
    last = {}
    ros = a6_probe.Ros("a10_probe_wait_loc")
    ros.node.create_subscription(String, "/hive/localization_state", lambda m: last.update(doc=_string_json(m)), 10)
    end = time.monotonic() + args.timeout
    try:
        while time.monotonic() < end:
            ros.rclpy.spin_once(ros.node, timeout_sec=0.05)
            if "doc" in last and bool(last["doc"].get("ok")) is want:
                break
    finally:
        ros.close()
    doc = last.get("doc")
    seen = doc is not None and bool(doc.get("ok")) is want
    print(f"wait-loc ok={args.ok}: {'seen' if seen else 'NOT seen'} within {args.timeout:g} s; last {json.dumps(doc)}")
    return 0 if seen else 1


def cmd_route_window(args):
    profile = subprocess.run([sys.executable, str(HERE / "fleet.py"), "profile"], capture_output=True, text=True,
                             timeout=15).stdout.strip()
    try:
        name, zones, routes = observer_place._arena(ROOT, profile)
        path, to = observer_place.route_path(name, zones, routes, args.route)
        start = routes[args.route].get("from")
        if start not in zones:
            raise observer_place.PlaceError(f"route {args.route} starts at {start!r}, not a zone of {name}")
        pts = between_zones(observer_place.samples(path, observer_place.SAMPLE_STEP_M),
                            [zones[start], zones[to]], args.zone_buffer)
    except (observer_place.PlaceError, ValueError) as exc:
        print(f"route-window: {exc}", file=sys.stderr)
        return 1
    ros = a6_probe.Ros("a10_probe_route_window")
    try:
        ros.spin_for(2.0)
        laser = ros.pose(MAP, args.laser)
    finally:
        ros.close()
    if "error" in laser:
        print(f"route-window: no {MAP} -> {args.laser}: {laser['error']}", file=sys.stderr)
        return 1
    try:
        b0, b1, d0, d1 = route_window(pts, (laser["x"], laser["y"], laser["yaw"]), args.margin_deg, args.range_margin)
    except ValueError as exc:
        print(f"route-window: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"profile": profile, "route": args.route, "laser": laser, "samples": len(pts),
                      "bearing_deg": [b0, b1], "distance_m": [d0, d1]}))
    print(f"--bearing {b0:g} {b1:g} --distance {d0:g} {d1:g}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a10_probe.py", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("watch")
    p.add_argument("--seconds", type=float, required=True)
    p.add_argument("--hz", type=float, default=20.0)
    p.add_argument("--car", action="append", required=True)
    p.add_argument("--legs", nargs="*", default=[])
    p.add_argument("--lead", type=float, default=1.0)
    p.add_argument("--set-pose", nargs="*", default=[])
    p.add_argument("--until", help="end early once this file exists")
    p.add_argument("--out", required=True)
    p = sub.add_parser("goto")
    for name in ("x", "y", "yaw"):
        p.add_argument(name, type=float)
    p.add_argument("--car", required=True)
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--out")
    p = sub.add_parser("wait-loc")
    p.add_argument("--ok", choices=("true", "false"), required=True)
    p.add_argument("--timeout", type=float, default=10.0)
    p = sub.add_parser("route-window")
    p.add_argument("--route", required=True)
    p.add_argument("--laser", default=LASER)
    p.add_argument("--margin-deg", type=float, default=10.0)
    p.add_argument("--range-margin", type=float, default=0.3)
    p.add_argument("--zone-buffer", type=float, default=0.3)
    args = parser.parse_args(argv)
    return {"watch": cmd_watch, "goto": cmd_goto, "wait-loc": cmd_wait_loc,
            "route-window": cmd_route_window}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
