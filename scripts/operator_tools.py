#!/usr/bin/env python3
"""The operator's truth-free tools (Phase A12): what a real-car session needs before it teaches places and a route
(the observer on its parking pose, the gripper on its places, a new track confirmed, the route window), with nothing
read from an emulator. Run in the car's domain: `source scripts/ros_env.sh <car>` first.

    operator_tools.py goto X Y YAW --car ID [--timeout S] [--out FILE]
        one NavigateToPose goal to the car's Nav2 (/navigate_to_pose), then the map pose at rest (TF map ->
        base_footprint). It puts a car where a place is then taught.
    operator_tools.py confirm --car ID [--timeout S] [--out FILE]
        tracked domain: one forward move of 0.3 s at 0.25 m/s through the car's guard (/hive/cmd_vel_timed, never
        /cmd_vel), then the track's verdict: the first /hive/track_state after the move that is confirmed and ok,
        else the last one seen within --timeout
    operator_tools.py wait-loc --ok true|false --timeout S
        tracked domain: wait until /hive/localization_state shows ok as asked; prints the last state
    operator_tools.py route-window --route ID [--margin-deg D] [--range-margin M] [--zone-buffer M]
        observer domain: the scan-frame bearing and distance window that covers the route (observer_place's path:
        the waypoints, then the approach to the `to` zone's centre) from where the laser stands now (TF map ->
        laser), printed as `--bearing FROM TO --distance MIN MAX` for `hive-agent teach route`. Only the corridor
        between the route's `from` and `to` zones is covered: samples within --zone-buffer (default 0.3 m) of
        either zone are left out, since the carrier waits there (a car in its own start zone would make the
        baseline unstable or read as an obstacle on its route)
    operator_tools.py camera-home ROBOT [--out FILE]
        A13 (scripts/camera_home.py): the only way back to a taught camera pose epoch after the car was moved (its
        own skills, teleop, a hand, an emulator set_pose). With the car put back on its mark, one fresh snapshot is
        matched against the newest taught area or floor snapshot of the robot that records a camera_epoch; PASS
        (>= perception.camera_home.min_matches inliers, offset <= max_offset_px) restores that epoch, otherwise
        REFUSED with the measured offset and inliers. The live frame is kept in runs/camera_home/<profile>/<robot>/.
        It moves nothing and asks for no "go"

goto and confirm move a car. Both are refused unless ROS_DOMAIN_ID is that car's own domain (fleet.<profile>.yaml),
so a goal never reaches another car (nor the emulator's control domain). On the desktop profile each prints
`MOTION REQUEST: <car> <what> <max speed> <max duration>` (the speed is the body's cap v_max_mps, which the guard
holds every command to) and sends nothing until the line "go" on stdin; any other line, or end of input, aborts with
nothing sent (rule 9). On the laptop profile (emulated and simulated cars only) they move without asking.

Nothing here reads emulator truth or the emulator's control domain: a test harness that wants truth reads it itself.
--root (default: the repo) holds fleet.*.yaml, robots/ and arena/.

Exit status: 0 done (goto: Nav2 SUCCEEDED; confirm: confirmed and ok; wait-loc: seen; camera-home: PASS), 1 failed
or refused, 2 usage.
"""
import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
if str(ROOT / "hive_agent") not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, str(ROOT / "hive_agent"))
import camera_home  # noqa: E402
import car_params  # noqa: E402
import fleet  # noqa: E402
import observer_place  # noqa: E402
from hive_agent.act.agenticros import GUARD_TIMED_TOPIC, AgenticRosError, SeqSource  # noqa: E402
from hive_agent.body import BodyLoadError, load_body  # noqa: E402
from hive_agent.teach import model as teach_model, store as teach_store  # noqa: E402

MAP, BASE, LASER = "map", "base_footprint", "laser"
NAV_ACTION = "/navigate_to_pose"
TRACK_TOPIC = "/hive/track_state"
LOC_TOPIC = "/hive/localization_state"
SETTLE_S = 1.5  # goto: the map pose is read this long after Nav2's result
SERVER_WAIT_S = 10.0
GUARD_WAIT_S = 5.0  # confirm: the guard's subscription to the timed input must show within this
CONFIRM_V_MPS = 0.25
CONFIRM_S = 0.3
MIN_RANGE_M = 0.3  # route-window never starts closer than this (the observer's own body)
GOAL_SUCCEEDED = 4  # action_msgs/GoalStatus


class Refused(Exception):
    """A request refused before anything is sent."""


# ------------------------------------------------------------------------------------------- pure helpers


def string_json(msg):
    """The JSON object of a std_msgs/String, never raising: {"raw": ...} when it is not one."""
    try:
        doc = json.loads(msg.data)
    except (ValueError, AttributeError):
        return {"raw": str(getattr(msg, "data", ""))[:200]}
    return doc if isinstance(doc, dict) else {"raw": doc}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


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


def confirm_verdict(seen, sent):
    """(passed, state, count) of the track states seen as (arrival time, doc) pairs: only those that arrived after
    the move at `sent` count (a track confirmed before it says nothing about this move); state is the first of them
    that is confirmed and ok, else the last of them (None when none came)."""
    after = [doc for ts, doc in seen if ts > sent]
    for state in after:
        if state.get("confirmed") is True and state.get("ok") is True:
            return True, state, len(after)
    return False, (after[-1] if after else None), len(after)


# ------------------------------------------------------------------------------------------- the moving car


def moving_car(root, car, environ):
    """(profile, params) of a car this process may move: its fleet entry and body resolve on the profile, and
    ROS_DOMAIN_ID is its own domain. Raises Refused."""
    try:
        profile = fleet.resolve_profile(environ, Path(root) / ".env")
        params = car_params.resolve(root, car, profile, fence=False)  # Nav2 holds the fence; a goal needs none here
    except (fleet.FleetError, car_params.CarParamsError) as exc:
        raise Refused(f"{car}: {exc}") from exc
    domain = environ.get("ROS_DOMAIN_ID", "")
    if domain != str(params["domain_id"]):
        raise Refused(f"ROS_DOMAIN_ID is {domain or 'unset'}, {car}'s domain is {params['domain_id']} "
                      f"(fleet.{profile}.yaml): run it under `source scripts/ros_env.sh {car}`")
    return profile, params


def goto_request(car, x, y, yaw, caps, timeout_s):
    return (f"{car} goto {caps['v_max_mps']:.2f} m/s {timeout_s:.0f} s (one NavigateToPose goal to its Nav2, to "
            f"x {x:g} y {y:g} yaw {yaw:g} in the map; the guard holds every command to v_max_mps "
            f"{caps['v_max_mps']:g}, w_max_radps {caps['w_max_radps']:g}; Nav2's result or {timeout_s:g} s ends it)")


def confirm_request(car, caps):
    return (f"{car} confirm {caps['v_max_mps']:.2f} m/s {CONFIRM_S:.1f} s (one timed move straight ahead at "
            f"{CONFIRM_V_MPS:g} m/s for {CONFIRM_S:g} s through the guard on {GUARD_TIMED_TOPIC}, about "
            f"{CONFIRM_V_MPS * CONFIRM_S:.3f} m; the body's cap v_max_mps is {caps['v_max_mps']:g})")


def approve(profile, request, stdin, write):
    """Rule 9: on the desktop profile (its cars are the real ones) the MOTION REQUEST and the literal line "go"."""
    if profile == "laptop":
        return
    write(f"MOTION REQUEST: {request}")
    write("type go and Enter to send it; anything else, or end of input, aborts with nothing sent")
    line = stdin.readline()
    if line.rstrip("\r\n") != "go":
        raise Refused(f"no 'go' line (got {line.rstrip(chr(10))!r}): aborted, nothing was sent")


# ------------------------------------------------------------------------------------------- ROS


class Ros:
    """One rclpy node in this process's domain, with a TF buffer."""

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


def send_goto(car, x, y, yaw, timeout_s, write):
    """The goal, its result and the map pose at rest: {car, goal, status, seconds, map} or {car, goal, error}."""
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient

    doc = {"car": car, "goal": {"x": x, "y": y, "yaw": yaw}}
    ros = Ros("operator_tools_goto")
    try:
        client = ActionClient(ros.node, NavigateToPose, NAV_ACTION)
        if not client.wait_for_server(timeout_sec=SERVER_WAIT_S):
            return {**doc, "error": f"{NAV_ACTION} has no server"}
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = MAP
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        started = time.monotonic()
        sent = client.send_goal_async(goal)
        ros.rclpy.spin_until_future_complete(ros.node, sent, timeout_sec=SERVER_WAIT_S)
        handle = sent.result() if sent.done() else None
        if handle is None or not handle.accepted:
            return {**doc, "error": "Nav2 did not accept the goal"}
        result = handle.get_result_async()
        ros.rclpy.spin_until_future_complete(ros.node, result, timeout_sec=timeout_s)
        status = result.result().status if result.done() and result.result() else None
        seconds = round(time.monotonic() - started, 1)
        ros.spin_for(SETTLE_S)
        return {**doc, "status": status, "seconds": seconds, "map": ros.pose(MAP)}
    finally:
        ros.close()


def send_confirm(car, timeout_s, write):
    """The move and the track's verdict: {car, move, passed, track, states} or {car, error}."""
    from std_msgs.msg import String

    seen = []
    ros = Ros("operator_tools_confirm")
    ros.node.create_subscription(String, TRACK_TOPIC, lambda m: seen.append((time.monotonic(), string_json(m))), 10)
    pub = ros.node.create_publisher(String, GUARD_TIMED_TOPIC, 10)
    try:
        end = time.monotonic() + GUARD_WAIT_S
        while pub.get_subscription_count() == 0 and time.monotonic() < end:
            ros.rclpy.spin_once(ros.node, timeout_sec=0.05)
        if pub.get_subscription_count() == 0:
            return {"car": car, "error": f"nothing subscribes to {GUARD_TIMED_TOPIC} within {GUARD_WAIT_S:g} s "
                                         "(is the car's guard up, in this domain?)"}
        ros.spin_for(0.5)  # the guard's side of the match settles too
        move = {"topic": GUARD_TIMED_TOPIC, "v": CONFIRM_V_MPS, "w": 0.0, "duration_s": CONFIRM_S,
                "seq": SeqSource().next()}
        sent = time.monotonic()
        pub.publish(String(data=json.dumps({k: move[k] for k in ("v", "w", "duration_s", "seq")})))
        write(f"confirm: sent {json.dumps(move)}")
        end = sent + timeout_s
        while time.monotonic() < end:
            ros.rclpy.spin_once(ros.node, timeout_sec=0.05)
            if confirm_verdict(seen, sent)[0]:
                break
    finally:
        ros.close()
    passed, state, count = confirm_verdict(seen, sent)
    return {"car": car, "move": move, "passed": passed, "seconds": round(time.monotonic() - sent, 1),
            "states": count, "track": state}


# ------------------------------------------------------------------------------------------- commands


def _write_doc(path, doc):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def cmd_goto(args, environ, stdin, write):
    profile, params = moving_car(args.root, args.car, environ)
    approve(profile, goto_request(args.car, args.x, args.y, args.yaw, params["caps"], args.timeout), stdin, write)
    doc = send_goto(args.car, args.x, args.y, args.yaw, args.timeout, write)
    _write_doc(args.out, doc)
    write(f"goto {json.dumps(doc)}")
    return 0 if doc.get("status") == GOAL_SUCCEEDED else 1


def cmd_confirm(args, environ, stdin, write):
    profile, params = moving_car(args.root, args.car, environ)
    if CONFIRM_V_MPS > params["caps"]["v_max_mps"]:
        raise Refused(f"{args.car}: the confirm move's {CONFIRM_V_MPS:g} m/s is above the body's cap v_max_mps "
                      f"{params['caps']['v_max_mps']:g} (the guard would clamp it: a refusal, not a clamp)")
    approve(profile, confirm_request(args.car, params["caps"]), stdin, write)
    doc = send_confirm(args.car, args.timeout, write)
    _write_doc(args.out, doc)
    write(f"confirm {json.dumps(doc)}")
    return 0 if doc.get("passed") is True else 1


def cmd_wait_loc(args, environ, stdin, write):
    from std_msgs.msg import String

    want = args.ok == "true"
    last = {}
    ros = Ros("operator_tools_wait_loc")
    ros.node.create_subscription(String, LOC_TOPIC, lambda m: last.update(doc=string_json(m)), 10)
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
    write(f"wait-loc ok={args.ok}: {'seen' if seen else 'NOT seen'} within {args.timeout:g} s; last {json.dumps(doc)}")
    return 0 if seen else 1


def cmd_route_window(args, environ, stdin, write):
    try:
        profile = fleet.resolve_profile(environ, Path(args.root) / ".env")
        name, zones, routes = observer_place._arena(args.root, profile)
        path, to = observer_place.route_path(name, zones, routes, args.route)
        start = routes[args.route].get("from")
        if start not in zones:
            raise observer_place.PlaceError(f"route {args.route} starts at {start!r}, not a zone of {name}")
        pts = between_zones(observer_place.samples(path, observer_place.SAMPLE_STEP_M),
                            [zones[start], zones[to]], args.zone_buffer)
    except (fleet.FleetError, observer_place.PlaceError, ValueError) as exc:
        print(f"route-window: {exc}", file=sys.stderr)
        return 1
    ros = Ros("operator_tools_route_window")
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
    write(json.dumps({"profile": profile, "route": args.route, "laser": laser, "samples": len(pts),
                      "bearing_deg": [b0, b1], "distance_m": [d0, d1]}))
    write(f"--bearing {b0:g} {b1:g} --distance {d0:g} {d1:g}")
    return 0


def take_snapshot(root, robot, profile, body, log_dir, environ):
    """PNG bytes of one snapshot of robot's camera through its generated AgenticROS config (read only: no motion)."""
    from hive_agent.core.instance import default_car_factory
    factory = default_car_factory(root, robot, profile, body, log_dir, environ)

    async def once():
        async with factory() as client:
            return (await client.snapshot()).data
    return asyncio.run(once())


def cmd_camera_home(args, environ, stdin, write):
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        body = load_body(root / "robots", args.robot, profile)
        view = teach_store.load_view(root, profile)
    except (fleet.FleetError, BodyLoadError, teach_model.ArenaDataError) as exc:
        raise Refused(str(exc)) from exc
    log_dir = root / "runs" / "camera_home" / profile / args.robot

    def snapshot():
        try:
            return take_snapshot(root, args.robot, profile, body, log_dir, environ)
        except (AgenticRosError, OSError) as exc:
            raise camera_home.HomeError(f"no snapshot of {args.robot}'s camera: {exc}") from exc
    try:
        doc = camera_home.home(root, profile, args.robot, body, view, snapshot, root / "runs", log_dir)
    except camera_home.HomeError as exc:
        raise Refused(str(exc)) from exc
    _write_doc(args.out, doc)
    write(json.dumps(doc))
    if doc["verdict"] != "PASS":
        raise Refused(doc["why"])
    write(f"camera-home {args.robot}: PASS against {doc['reference']['what']} (epoch {doc['epoch']}): {doc['why']}")
    return 0


def parser():
    p = argparse.ArgumentParser(prog="operator_tools.py", description=__doc__.splitlines()[0])
    p.add_argument("--root", default=str(fleet.DEFAULT_ROOT),
                   help="directory holding fleet.*.yaml, robots/ and arena/ (default: the repo)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("goto")
    for name in ("x", "y", "yaw"):
        s.add_argument(name, type=float)
    s.add_argument("--car", required=True)
    s.add_argument("--timeout", type=float, default=90.0)
    s.add_argument("--out")
    s = sub.add_parser("confirm")
    s.add_argument("--car", required=True)
    s.add_argument("--timeout", type=float, default=12.0)
    s.add_argument("--out")
    s = sub.add_parser("wait-loc")
    s.add_argument("--ok", choices=("true", "false"), required=True)
    s.add_argument("--timeout", type=float, default=10.0)
    s = sub.add_parser("route-window")
    s.add_argument("--route", required=True)
    s.add_argument("--laser", default=LASER)
    s.add_argument("--margin-deg", type=float, default=10.0)
    s.add_argument("--range-margin", type=float, default=0.3)
    s.add_argument("--zone-buffer", type=float, default=0.3)
    s = sub.add_parser("camera-home")
    s.add_argument("robot")
    s.add_argument("--out")
    return p


def _print_line(line):
    print(line, flush=True)


def main(argv=None, environ=None, stdin=None, write=None):
    args = parser().parse_args(argv)
    for name in ("x", "y", "yaw", "timeout"):
        value = getattr(args, name, None)
        if value is not None and not math.isfinite(value):
            print(f"{args.cmd}: {name} must be a finite number, got {value}", file=sys.stderr)
            return 2
    if getattr(args, "timeout", 1.0) <= 0:
        print(f"{args.cmd}: --timeout must be > 0 s", file=sys.stderr)
        return 2
    command = {"goto": cmd_goto, "confirm": cmd_confirm, "wait-loc": cmd_wait_loc,
               "route-window": cmd_route_window, "camera-home": cmd_camera_home}[args.cmd]
    try:
        return command(args, os.environ if environ is None else environ, stdin or sys.stdin, write or _print_line)
    except Refused as exc:
        (write or _print_line)(f"{args.cmd}: REFUSED: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
