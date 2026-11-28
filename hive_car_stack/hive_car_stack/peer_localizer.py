"""The peer localizer (phase A10, docs/TRACKING.md): a sensorless car's pose from another car's lidar.

One process, two rclpy contexts (like the emulator): the observer's ROS domain and the tracked car's. Everything it
decides is hive_car_stack.localizer_core (pure, tested on recorded scans); this module is its ROS wiring plus three
rules of its own (scan_time, nav_gate, the start-up checks).

    observer domain   in   /scan, TF map -> laser, /map (one snapshot at start), /hive/localization_state,
                           /hive/guard_state
                      out  /hive/observer_lease  String JSON {tracked, epoch, since} at 2 Hz while it runs
    tracked domain    in   /cmd_vel (the tracked car's guard output: the EKF's input),
                           /hive/track/cmd_vel_nav (the tracked car's Nav2 output)
                      out  /hive/robot_pose (PoseStamped per measurement update, only when ok),
                           /hive/localization_state {ok, epoch (= the observer's), age_s} and /hive/track_state at
                           5 Hz always, TF map -> odom (identity) + odom -> base and /odom at 20 Hz only when ok,
                           /hive/cmd_vel_nav (the guard's nav input): Nav2's twists forwarded only while ok

Nav2 keeps steering on the last TF it has (latest-time lookups), so a pose that stops alone would not stop the car:
the nav gate forwards nothing while not ok and sends one zero on the ok -> not ok edge after motion (the guard's
nav deadman, 0.4 s, is the backstop). Start-up refuses (exit 2) unless, within START_WAIT_S, the observer's map,
its localization ok with an epoch, its guard idle and its TF map -> laser and map -> base are all there; the epoch
then read is the lease's for the whole run (a new observer epoch = its map changed: not ok until restarted).

    python -m hive_car_stack.peer_localizer --params track-params.json --initial X,Y,YAW --at LOCATION --out DIR

--initial is operator input (evidence "operator", written to DIR/start.json with the map snapshot: DIR/map.yaml is
the tracked car's static map for its Nav2, DIR/observer_map.yaml the observer's map as received). Exit status: 0
stopped by a signal, 1 exception, 2 refused at start, 3 another peer localizer runs in the tracked domain.
"""
import argparse
import hashlib
import json
import math
import signal
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from hive_car_stack import localizer_core as lc
from hive_car_stack import track_core as tc
from hive_car_stack.pose_publisher import yaw_of

NODE_NAME = "hive_peer_localizer"           # tracked domain: one per tracked car
OBSERVER_NODE_NAME = "hive_peer_observer"   # observer domain
START_SCHEMA = "hive.track-start.v1"
CLOCK_SLACK_S = 0.2       # a scan's tick at most this far from its arrival (one clock on the laptop)
ZERO_WINDOW_S = 0.5       # a nav twist forwarded at most this long ago may still move the car (guard deadman 0.4 s)
EPS = 1e-6
TF_RATE_HZ = 20.0
STATE_RATE_HZ = 5.0
LEASE_RATE_HZ = 2.0
START_WAIT_S = 20.0
SETTLE_S = 2.0
POLL_S = 0.05
JOIN_TIMEOUT_S = 5.0
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)


# ------------------------------------------------------------------------------------------------ pure rules


def scan_time(stamp_s, scan_time_s, arrival, slack_s=CLOCK_SLACK_S):
    """The time of one scan (its tick: the emulator and sllidar stamp a scan scan_time before its end) or None when
    it is not within slack_s of its arrival (stale, or from another clock)."""
    t = float(stamp_s) + float(scan_time_s)
    if not math.isfinite(t) or abs(arrival - t) > slack_s:
        return None
    return t


@dataclass(frozen=True)
class NavGate:
    last_t: Optional[float] = None  # the time of the last twist forwarded
    moving: bool = False            # that twist was nonzero and no zero followed it


def nav_gate(gate, ok, now, twist=None):
    """(gate, out): out = the twist to publish on the guard's nav input now, or None. While ok a twist from Nav2
    passes; while not ok nothing passes, and one zero goes out after motion forwarded within ZERO_WINDOW_S."""
    if ok:
        if twist is None:
            return gate, None
        v, w = float(twist[0]), float(twist[1])
        return NavGate(now, abs(v) > EPS or abs(w) > EPS), (v, w)
    if gate.moving and gate.last_t is not None and now - gate.last_t <= ZERO_WINDOW_S:
        return NavGate(now, False), (0.0, 0.0)
    return (NavGate(gate.last_t, False) if gate.moving else gate), None


def exit_zero_needed(gate, now):
    return gate.moving and gate.last_t is not None and now - gate.last_t <= ZERO_WINDOW_S


def parse_initial(text):
    """The operator's initial pose 'x,y,yaw' (map frame, metres and radians). Raises ValueError."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 3:
        raise ValueError(f"--initial must be x,y,yaw, got {text!r}")
    values = tuple(float(p) for p in parts)
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"--initial must be finite numbers, got {text!r}")
    return values


def _doc(text):
    try:
        doc = json.loads(text)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def observer_state(text):
    """(ok, epoch) of the observer's /hive/localization_state; a field of the wrong type is None (never ok)."""
    doc = _doc(text) or {}
    ok, epoch = doc.get("ok"), doc.get("epoch")
    ok = ok if isinstance(ok, bool) else None
    epoch = epoch if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0 else None
    return ok, epoch


def guard_mode(text):
    mode = (_doc(text) or {}).get("mode")
    return mode if isinstance(mode, str) else None


# ------------------------------------------------------------------------------------------------ ROS wiring


class _Domain:
    """One rclpy context in one ROS domain with its own executor thread."""

    def __init__(self, domain_id, name):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        self.context = Context()
        rclpy.init(context=self.context, domain_id=int(domain_id), args=[],
                   signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node(name, context=self.context, enable_rosout=False, start_parameter_services=False)
        self._executor = SingleThreadedExecutor(context=self.context)
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._spin, name=f"spin-{name}", daemon=True)
        self._thread.start()

    def _spin(self):
        from rclpy.executors import ExternalShutdownException
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def close(self):
        """The emulator's order: shut the context down, join the spin thread, then destroy the node (a node
        destroyed under a spinning executor aborts the process in C++)."""
        self.context.try_shutdown()
        self._thread.join(JOIN_TIMEOUT_S)
        if not self._thread.is_alive():
            self.node.destroy_node()


def _stamp(t):
    from rclpy.time import Time
    return Time(nanoseconds=int(round(t * 1e9))).to_msg()


def _seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def _quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class Localizer:
    def __init__(self, doc, params, initial, at, out, obs, trk):
        from geometry_msgs.msg import PoseStamped, Twist
        from nav_msgs.msg import OccupancyGrid, Odometry
        from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                               qos_profile_sensor_data)
        from std_msgs.msg import String
        from tf2_ros import Buffer, TransformBroadcaster, TransformListener
        self._msgs = {"PoseStamped": PoseStamped, "Twist": Twist, "Odometry": Odometry, "String": String}
        self.doc, self.params, self.initial, self.at, self.out = doc, params, initial, at, Path(out)
        self.obs, self.trk = obs, trk
        self.topics = doc["topics"]
        self.lock = threading.Lock()
        self.failure = None
        self.s = None
        self.gate = NavGate()
        self.since = None
        self.last_scan_t = None
        self.counts = {"scans": 0, "dropped_time": 0, "no_tf": 0, "stale_order": 0, "forwarded": 0, "blocked": 0}
        self._map = None
        self._obs_loc = None   # (ok, epoch, arrival) before the track starts
        self._obs_guard = None
        reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                              history=HistoryPolicy.KEEP_LAST, depth=10)
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self._reliable, self._sensor = reliable, qos_profile_sensor_data
        o, t = obs.node, trk.node
        self.buffer = Buffer()
        self._listener = TransformListener(self.buffer, o, spin_thread=False)
        o.create_subscription(OccupancyGrid, self.topics["map"], self._guarded(self._on_map), latched)
        o.create_subscription(String, self.topics["state"], self._guarded(self._on_obs_loc), reliable)
        o.create_subscription(String, self.topics["guard_state"], self._guarded(self._on_obs_guard), reliable)
        self.lease_pub = o.create_publisher(String, self.topics["lease"], reliable)
        self.pose_pub = t.create_publisher(PoseStamped, self.topics["pose"], reliable)
        self.state_pub = t.create_publisher(String, self.topics["state"], reliable)
        self.track_pub = t.create_publisher(String, self.topics["track_state"], reliable)
        self.nav_pub = t.create_publisher(Twist, self.topics["nav_out"], reliable)
        self.odom_pub = t.create_publisher(Odometry, self.topics["odom"], reliable)
        self.tf = TransformBroadcaster(t)

    # -------------------------------------------------------------- callbacks

    def _guarded(self, fn):
        def run(*args):
            if self.failure is not None:
                return
            try:
                fn(*args)
            except Exception:  # noqa: BLE001 - any failure ends the localizer (exit 1); never half-alive
                self.failure = traceback.format_exc()
        return run

    def _on_map(self, msg):
        with self.lock:
            if self._map is None:
                self._map = msg

    def _on_obs_loc(self, msg):
        ok, epoch = observer_state(msg.data)
        now = time.time()
        with self.lock:
            self._obs_loc = (ok, epoch, now)
            if self.s is not None:
                self.s = lc.on_observer_localization(self.s, ok, epoch, now)

    def _on_obs_guard(self, msg):
        mode = guard_mode(msg.data)
        now = time.time()
        with self.lock:
            self._obs_guard = (mode, now)
            if self.s is not None:
                self.s = lc.on_observer_guard(self.s, mode, now)

    def _on_cmd(self, msg):
        now = time.time()
        with self.lock:
            self.s = lc.on_cmd(self.s, msg.linear.x, msg.angular.z, now)

    def _on_nav(self, msg):
        now = time.time()
        with self.lock:
            ok, _ = lc.judge(self.s, now)
            self.gate, out = nav_gate(self.gate, ok, now, (msg.linear.x, msg.angular.z))
            self.counts["forwarded" if out is not None and ok else "blocked"] += 1
        self._send(out)

    def _send(self, out):
        if out is None:
            return
        twist = self._msgs["Twist"]()
        twist.linear.x, twist.angular.z = out
        self.nav_pub.publish(twist)

    def _laser_pose(self, frame):
        from rclpy.time import Time
        try:
            tr = self.buffer.lookup_transform("map", frame, Time()).transform
        except Exception:  # noqa: BLE001 - no transform (yet): no pose of the laser
            return None
        q = tr.rotation
        return float(tr.translation.x), float(tr.translation.y), yaw_of(q.x, q.y, q.z, q.w)

    def _on_scan(self, msg):
        arrival = time.time()
        t = scan_time(_seconds(msg.header.stamp), msg.scan_time, arrival)
        if t is None:
            with self.lock:
                self.counts["dropped_time"] += 1
            return
        laser = self._laser_pose(msg.header.frame_id)
        if laser is None:
            with self.lock:
                self.counts["no_tf"] += 1
            return
        pts = tc.scan_points(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max, laser)
        with self.lock:
            if self.last_scan_t is not None and t <= self.last_scan_t:
                self.counts["stale_order"] += 1
                return
            self.last_scan_t = t
            self.counts["scans"] += 1
            self.s, pose = lc.on_scan(self.s, pts, t)
        if pose is not None:
            pt, x, y, yaw = pose
            m = self._msgs["PoseStamped"]()
            m.header.stamp, m.header.frame_id = _stamp(pt), "map"
            m.pose.position.x, m.pose.position.y = x, y
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = _quat(yaw)
            self.pose_pub.publish(m)

    def _tick(self):
        now = time.time()
        with self.lock:
            self.s = lc.tick(self.s, now)
            ok, _ = lc.judge(self.s, now)
            pose = lc.tf_pose(self.s, now)
            self.gate, out = nav_gate(self.gate, ok, now)
        self._send(out)
        if pose is not None:
            self._publish_tf(pose, now)

    def _publish_tf(self, pose, now):
        from geometry_msgs.msg import TransformStamped
        x, y, yaw, v, w = pose
        stamp, base = _stamp(now), self.doc["tracked"]["base_frame"]
        identity = TransformStamped()
        identity.header.stamp, identity.header.frame_id, identity.child_frame_id = stamp, "map", "odom"
        identity.transform.rotation.w = 1.0
        body = TransformStamped()
        body.header.stamp, body.header.frame_id, body.child_frame_id = stamp, "odom", base
        body.transform.translation.x, body.transform.translation.y = x, y
        r = body.transform.rotation
        r.x, r.y, r.z, r.w = _quat(yaw)
        self.tf.sendTransform([identity, body])
        odom = self._msgs["Odometry"]()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, "odom", base
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation = r
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = v, w
        self.odom_pub.publish(odom)

    def _states(self):
        now = time.time()
        with self.lock:
            loc, track = lc.localization_doc(self.s, now), lc.track_state_doc(self.s, now)
            track = {**track, "counts": dict(self.counts)}
        String = self._msgs["String"]
        self.state_pub.publish(String(data=lc.text(loc)))
        self.track_pub.publish(String(data=lc.text(track)))

    def _lease(self):
        with self.lock:
            doc = lc.lease_doc(self.s, self.since)
        self.lease_pub.publish(self._msgs["String"](data=lc.text(doc)))

    # -------------------------------------------------------------- start-up

    def _others(self, stop):
        deadline = time.monotonic() + SETTLE_S
        while True:
            names = [n for n, _ in self.trk.node.get_node_names_and_namespaces() if n == NODE_NAME][1:]
            if names or stop.signal is not None or time.monotonic() >= deadline:
                return len(names)
            time.sleep(POLL_S)

    def _missing(self):
        """What the start still waits for (empty: ready)."""
        with self.lock:
            m, loc, guard = self._map, self._obs_loc, self._obs_guard
        now, out = time.time(), []
        if m is None:
            out.append(f"the observer's {self.topics['map']}")
        if loc is None or now - loc[2] > self.params.fresh_s or loc[0] is not True or loc[1] is None:
            out.append(f"the observer's localization ok with an epoch (last {loc and loc[:2]})")
        if guard is None or now - guard[1] > self.params.fresh_s:
            out.append("the observer's guard state")
        for frame in (self.doc["observer"]["lidar_frame"], self.doc["observer"]["base_frame"]):
            if self._laser_pose(frame) is None:
                out.append(f"TF map -> {frame} in the observer's domain")
        return out

    def _write_maps(self, grid, nav, observer_pose, lease_epoch):
        self.out.mkdir(parents=True, exist_ok=True)
        files = {}
        for stem, g in (("map", nav), ("observer_map", grid)):
            pgm = lc.pgm_bytes(g)
            (self.out / f"{stem}.pgm").write_bytes(pgm)
            text = json.dumps(lc.map_yaml(g, f"{stem}.pgm")) + "\n"  # JSON is YAML: map_server reads it
            (self.out / f"{stem}.yaml").write_text(text, encoding="utf-8")
            files[f"{stem}.pgm"] = hashlib.sha256(pgm).hexdigest()
            files[f"{stem}.yaml"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        x, y, yaw = self.initial
        start = {
            "schema": START_SCHEMA, "tracked": self.params.tracked_id, "observer": self.params.observer_id,
            "at": self.at, "initial": {"x": x, "y": y, "yaw": yaw, "evidence": "operator"},
            "lease_epoch": lease_epoch, "since": self.since,
            "observer_pose": dict(zip(("x", "y", "yaw"), observer_pose)),
            "params_sha256": hashlib.sha256(json.dumps(self.doc, sort_keys=True).encode("utf-8")).hexdigest(),
            "files": files,
        }
        (self.out / "start.json").write_text(json.dumps(start, indent=2) + "\n", encoding="utf-8")
        return start

    def _begin(self):
        """The track at the operator's pose on a snapshot of the observer's map. Returns the start document or
        raises ValueError (refused)."""
        with self.lock:
            m, loc, guard = self._map, self._obs_loc, self._obs_guard
        if guard[0] != "idle":
            raise ValueError(f"the observer's guard is in mode {guard[0]!r}, not idle: it must stand still")
        info, o = m.info, m.info.origin
        grid = lc.grid_of(info.width, info.height, info.resolution, o.position.x, o.position.y,
                          yaw_of(o.orientation.x, o.orientation.y, o.orientation.z, o.orientation.w), m.data)
        p = self.params
        static = tc.StaticMap.build(grid, p.boundary, p.clearance_m, p.track.box, self.initial, p.clear_margin_m)
        observer_pose = self._laser_pose(self.doc["observer"]["base_frame"])
        nav = lc.nav_grid(grid, p.track.box, self.initial, p.clear_margin_m, p.observer_box, observer_pose)
        self.since = time.time()
        start = self._write_maps(grid, nav, observer_pose, loc[1])
        with self.lock:
            s = lc.start(p, static, self.initial, loc[1], self.since)
            s = lc.on_observer_localization(s, loc[0], loc[1], loc[2])
            self.s = lc.on_observer_guard(s, guard[0], guard[1])
        return start

    def _run_track(self):
        from sensor_msgs.msg import LaserScan
        o, t = self.obs.node, self.trk.node
        Twist = self._msgs["Twist"]
        o.create_subscription(LaserScan, self.doc["observer"]["scan_topic"], self._guarded(self._on_scan),
                              self._sensor)
        o.create_timer(1.0 / LEASE_RATE_HZ, self._guarded(self._lease))
        t.create_subscription(Twist, self.doc["tracked"]["cmd_vel_topic"], self._guarded(self._on_cmd),
                              self._reliable)
        t.create_subscription(Twist, self.topics["nav_in"], self._guarded(self._on_nav), self._reliable)
        t.create_timer(1.0 / TF_RATE_HZ, self._guarded(self._tick))
        t.create_timer(1.0 / STATE_RATE_HZ, self._guarded(self._states))

    def serve(self, stop):
        log = self.trk.node.get_logger()
        others = self._others(stop)
        if others:
            log.error(f"refused: another {NODE_NAME} is in ROS domain {self.doc['tracked']['domain_id']}: one peer "
                      "localizer per tracked car")
            return 3
        deadline = time.monotonic() + START_WAIT_S
        missing = self._missing()
        while missing and stop.signal is None and self.failure is None and time.monotonic() < deadline:
            time.sleep(POLL_S * 4)
            missing = self._missing()
        if stop.signal is not None:
            return 0
        if self.failure is not None:
            log.error(f"a callback raised during start-up:\n{self.failure}")
            return 1
        if missing:
            log.error(f"refused: not within {START_WAIT_S:g} s: {'; '.join(missing)}")
            return 2
        try:
            start = self._begin()
        except ValueError as exc:
            log.error(f"refused: {exc}")
            return 2
        self._run_track()
        log.info(f"tracking {self.params.tracked_id} from {self.params.observer_id} in epoch {start['lease_epoch']} "
                 f"at {self.at} {self.initial} (operator); maps and start.json in {self.out}")
        try:
            while stop.signal is None and self.failure is None:
                time.sleep(POLL_S)
        finally:
            with self.lock:
                need = exit_zero_needed(self.gate, time.time())
                self.gate = NavGate()
            if need:
                self._send((0.0, 0.0))
                time.sleep(0.1)  # let the zero leave before the context goes down
        if self.failure is not None:
            log.error(f"a callback raised, stopping:\n{self.failure}")
            return 1
        log.info(f"{stop.signal}: stopping ({self.counts})")
        return 0


# ------------------------------------------------------------------------------------------------ entry point


class StopRequest:
    def __init__(self):
        self.signal = None

    def __call__(self, signum, _frame):
        if self.signal is None:
            self.signal = signal.Signals(signum).name


@contextmanager
def stop_signals():
    stop = StopRequest()
    previous = {sig: signal.signal(sig, stop) for sig in STOP_SIGNALS}
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _parser():
    parser = argparse.ArgumentParser(prog="peer_localizer", description="The A10 peer localizer of one tracked car.")
    parser.add_argument("--params", required=True, metavar="FILE", help="hive.track-params.v1 (track_params.py)")
    parser.add_argument("--initial", required=True, metavar="X,Y,YAW", help="the operator's initial pose (map)")
    parser.add_argument("--at", required=True, metavar="LOCATION", help="the location id the operator placed it at")
    parser.add_argument("--out", required=True, metavar="DIR", help="the run directory (maps, start.json)")
    return parser


def _refuse(message):
    print(f"peer_localizer: refused: {message}", file=sys.stderr)
    return 2


def main(argv=None):
    args = _parser().parse_args(sys.argv[1:] if argv is None else argv)
    try:
        doc = json.loads(Path(args.params).read_text(encoding="utf-8"))
        params = lc.params_from_dict(doc)
        initial = parse_initial(args.initial)
        domains = (doc["observer"]["domain_id"], doc["tracked"]["domain_id"])
        if not all(isinstance(d, int) and not isinstance(d, bool) for d in domains) or domains[0] == domains[1]:
            raise ValueError(f"the observer's and the tracked car's domains must be two integers, got {domains}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return _refuse(str(exc))
    with stop_signals() as stop:
        obs = _Domain(domains[0], OBSERVER_NODE_NAME)
        try:
            trk = _Domain(domains[1], NODE_NAME)
            try:
                return Localizer(doc, params, initial, args.at, args.out, obs, trk).serve(stop)
            finally:
                trk.close()
        finally:
            obs.close()


if __name__ == "__main__":
    sys.exit(main())
