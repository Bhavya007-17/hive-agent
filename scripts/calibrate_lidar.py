#!/usr/bin/env python3
"""Phase B5: self-calibration of a lidar body (no camera); scripts/calibrate.py runs it for a body whose sensor is a
lidar. A mission like B3's (desktop: MISSION REQUEST, then "go"; the laptop's emulated robot needs none):

    icp       the robot's own 2D ICP odometry: rtabmap icp_odometry with nav_up's registration parameters
              (scripts/nav_params.py _icp), but frame_id = the lidar's own frame, odom = /hive/icp/odom, no TF: the
              mount is what this measures, so nothing may assume it. Started and stopped here, in the car's domain.
    static    the scan's rate (observed, from the scans received)
    still     ICP's standing-still noise over calibration.still_s
    ramps     +v then +w steps through the guard's /hive/cmd_vel_timed (B3's ramps, signs, confirmation, steps back);
              a straight step "moved" by the laser's travel, a turn by ICP's yaw. The laser's direction of travel of
              the moving +v steps becomes the axis the later straight steps are measured along
    gains     B3's levels per axis and direction, the motor lag fit, the coast
    mount     hive_agent.calib.lidar.solve_mount: the laser frame's yaw in the base frame from the straight steps'
              direction of travel, its offset from the pivot steps (pivots on one wheel), the straight drive's sign;
              ahead / behind the axle from the body's CAD (the URDF its facts cite) when the profile does not already
              know the mount yaw (the laptop's emulated body)
    bumper    every step (the direction of travel is unknown before it is measured) needs the lidar's room: the
              nearest return less the footprint's diagonal >= calibration.margin_m + twice the step's expected travel
              (a pivot sweeps the diagonal), and is stopped (a timed zero) if the room falls under the margin
An ICP reading lost (or none within behavior.vo_stale_periods scan periods) during a dynamic step aborts: no overlay.
Otherwise robots/<id>.self.yaml (self_measured: deadband, response, motor lag, lidar.mount_x/y/yaw) and the raw data
under runs/calib/<id>/<stamp>/.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import calibrate as cb
import nav_params
from hive_agent.body import loader
from hive_agent.calib import analysis, lidar as cl, overlay
from hive_agent.policy import load_policy, policy_path

ICP_ODOM, ICP_INFO, ICP_FRAME = "/hive/icp/odom", "/hive/icp/odom_info", "hive_icp_odom"
CALIB_SCAN = "/hive/calib/scan"   # the lidar's scan less the robot's own body (self_filter learn): what ICP reads
REPO = Path(__file__).resolve().parent.parent
say = cb.say


class LidarConfigError(ValueError):
    pass


def _value(body, key):
    fact = body.facts.get(key)
    return None if fact is None else fact.value


def lidar_sensor(body):
    ids = [s.id for s in body.model.sensors if getattr(s, "kind", None) == "lidar"]
    return ids[0] if ids else None


def lidar_config(root, robot_id, profile, now=None):
    """What a lidar body's calibration reads (module doc); LidarConfigError names what is unknown."""
    root = Path(root)
    robots = root / "robots"
    body = loader.load_body(robots, robot_id, profile)
    base = loader.load_body(robots, robot_id, profile, with_self=False)
    sid = lidar_sensor(body)
    if sid is None:
        raise LidarConfigError(f"{robot_id} has no lidar")
    keys = {"topic": f"{sid}.topic", "frame_id": f"{sid}.frame_id", "rate_hz": f"{sid}.rate_hz",
            "range_min_m": f"{sid}.range_min_m", "range_max_m": f"{sid}.range_max_m",
            "wheel_base_m": "drive.wheel_base_m", "length_m": "body.length_m", "width_m": "body.width_m"}
    got = {name: _value(body, key) for name, key in keys.items()}
    unknown = [keys[n] for n, v in got.items() if v is None]
    if unknown:
        raise LidarConfigError(f"{robot_id}: {', '.join(unknown)} unknown on profile {profile} (never a default)")
    policy = load_policy(policy_path(root))
    due = overlay.calibration_due(overlay.read_self(root, robot_id), base.digest, profile,
                                  policy.value("calibration.max_age_h"), now, required=overlay.LIDAR_REQUIRED_KEYS)
    yaw_hint = _value(base, f"{sid}.mount_yaw_rad")
    cad = None
    diag = math.hypot(got["length_m"], got["width_m"])
    # the body's reach from the lidar (the farthest footprint point): the CAD's when the body cites one, else on a
    # profile that knows the mount (the laptop's emulated body, its footprint centred on the axle midpoint) from it,
    # else the footprint diagonal (the lidar may sit at a corner)
    mx, my = _value(base, f"{sid}.mount_x_m"), _value(base, f"{sid}.mount_y_m")
    if mx is not None and my is not None:
        reach = max(math.hypot(sx * got["length_m"] / 2 - mx, sy * got["width_m"] / 2 - my)
                    for sx in (1, -1) for sy in (1, -1))
        reach_src = f"the profile's {sid}.mount_x/y_m and the footprint centred on the axle midpoint"
    else:
        reach, reach_src = diag, "the footprint diagonal"
    if yaw_hint is None:
        urdf = cl.cited_urdf(root, robot_id)
        if urdf is None:
            raise LidarConfigError(f"{robot_id}: the mount yaw is unknown and the body cites no single URDF: ahead / "
                                   "behind the axle is not declared")
        link, xy, ahead, track = cl.cad_lidar(urdf.read_text(encoding="utf-8"), kind="lidar")
        cad = {"urdf": str(urdf.relative_to(root)), "link": link, "from_axle_m": list(xy), "ahead_sign": ahead,
               "track_m": track}
        reach = cl.cad_reach(urdf.read_text(encoding="utf-8"), got["length_m"], got["width_m"], kind="lidar")
        reach_src = f"the CAD {cad['urdf']} (the wheels' rear + body.length_m, body.width_m, the lidar link)"
    return {"robot_id": robot_id, "profile": profile, "body_digest": base.digest, "calibrated": due is None,
            "due": due, "sensor": sid, "caps": {"v_max_mps": float(body.safety["v_max_mps"]),
                                                "w_max_radps": float(body.safety["w_max_radps"])},
            "wheel_base_m": got["wheel_base_m"], "lidar": {k: got[k] for k in ("topic", "frame_id", "rate_hz",
                                                                                "range_min_m", "range_max_m")},
            "reach_m": round(reach, 4), "reach_source": reach_src, "yaw_hint": yaw_hint, "cad": cad,
            # the pivot wheel's place: the CAD's track (the real car), else the drive's wheel base, which is the
            # laptop emulator's kinematics (B5 DECISIONS: the car code's 0.2032 m is its mixing constant)
            "track_m": cad["track_m"] if cad else got["wheel_base_m"]}


# ------------------------------------------------------------------------------------------- ROS side


class LidarProbe:
    """ICP readings (stamp, recv, yaw, (x, y), lost), the newest scan, guard states and the guard's timed input."""

    def __init__(self, scan_topic):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String
        self.rclpy, self._String = rclpy, String
        rclpy.init(args=[])
        self.node = rclpy.create_node(f"hive_calibrate_lidar_{os.getpid()}")
        sensor = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                            durability=DurabilityPolicy.VOLATILE)
        guard = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                           history=HistoryPolicy.KEEP_LAST, depth=10)
        self.lock = threading.Lock()
        self.vo, self.scans = [], []
        self.guard = None
        self.scan_meta = None
        self.node.create_subscription(Odometry, ICP_ODOM, self._on_odom, sensor)
        self.node.create_subscription(LaserScan, scan_topic, self._on_scan, sensor)
        self.node.create_subscription(String, cb.GUARD_TOPIC, self._on_guard, guard)
        self.timed = self.node.create_publisher(String, cb.TIMED_TOPIC, guard)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except Exception:  # shutdown
            pass

    def _on_odom(self, msg):
        q, p = msg.pose.pose.orientation, msg.pose.pose.position
        lost = msg.pose.covariance[0] >= cb.LOST_COVARIANCE or (q.x == q.y == q.z == q.w == 0.0)
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.vo.append((stamp, time.monotonic(), yaw, (p.x, p.y), bool(lost)))
            del self.vo[:-3000]

    def _on_scan(self, msg):
        with self.lock:
            self.scans.append((time.monotonic(), list(msg.ranges)))
            del self.scans[:-50]
            self.scan_meta = {"range_min": msg.range_min, "range_max": msg.range_max, "beams": len(msg.ranges),
                              "frame_id": msg.header.frame_id, "angle_increment": msg.angle_increment}

    def _on_guard(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.guard = (time.monotonic(), data)

    def vo_since(self, t):
        with self.lock:
            return [r for r in self.vo if r[1] >= t]

    def latest_vo(self):
        with self.lock:
            return self.vo[-1] if self.vo else None

    def latest_scan(self):
        with self.lock:
            return self.scans[-1] if self.scans else None

    def recent_scans(self, t):
        with self.lock:
            return [s[1] for s in self.scans if s[0] >= t]

    def scan_times(self):
        with self.lock:
            return [s[0] for s in self.scans]

    def guard_state(self):
        with self.lock:
            return self.guard

    def send_timed(self, v, w, duration_s, seq):
        self.timed.publish(self._String(data=json.dumps({"v": float(v), "w": float(w), "duration_s": float(duration_s),
                                                          "seq": int(seq)})))

    def close(self):
        self.executor.shutdown()
        self.thread.join(2.0)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def icp_params(cfg):
    """nav_up's ICP registration (nav_params._icp) in the lidar's own frame, no TF, our odom topic."""
    doc = nav_params._icp(cfg["lidar"]["frame_id"], {"x": 0.0, "y": 0.0, "yaw": 0.0}, cfg["lidar"]["topic"])
    doc.pop("_remap_scan")
    p = doc["icp_odometry"]["ros__parameters"]
    p.update({"odom_frame_id": ICP_FRAME, "publish_tf": False})
    return {"hive_icp": doc["icp_odometry"]}


def icp_up(cfg, out, learn_s, share):
    """[the self filter, icp_odometry], each in its own session. The filter (hive_car_stack.self_filter learn) drops
    the beams that return nearer than the body's reach in `share` of the scans of the first learn_s seconds (the
    robot stands still: nothing has moved it yet), so ICP never registers the robot's own body (static points in
    the laser frame pull ICP toward no motion); ICP reads the filtered scan only."""
    import yaml
    path = out / "icp.yaml"
    path.write_text(yaml.safe_dump(icp_params(cfg), sort_keys=False), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [
        str(REPO / "hive_car_stack"), str(REPO / "hive_agent"), os.environ.get("PYTHONPATH", "")]))}
    fcmd = [sys.executable, "-m", "hive_car_stack.self_filter", "--in", cfg["lidar"]["topic"], "--out", CALIB_SCAN,
            "learn", "--learn-s", repr(float(learn_s)), "--reach", repr(float(cfg["reach_m"])),
            "--share", repr(float(share))]
    flog = open(out / "self_filter.log", "w", encoding="utf-8")
    filt = subprocess.Popen(fcmd, stdout=flog, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    say(f"self filter started (pgid {filt.pid}): learns the robot's own beams over {learn_s:g} s "
        "(calibration.still_s, policy), then ICP reads " + CALIB_SCAN)
    log = open(out / "icp.log", "w", encoding="utf-8")
    cmd = ["ros2", "run", "rtabmap_odom", "icp_odometry", "--ros-args", "-r", "__node:=hive_icp",
           "-r", f"scan:={CALIB_SCAN}", "-r", f"odom:={ICP_ODOM}", "-r", f"odom_info:={ICP_INFO}",
           "--params-file", str(path)]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    say(f"icp_odometry started (pgid {proc.pid}): {' '.join(cmd[4:])}")
    return [filt, proc]


def icp_down(procs):
    for proc in reversed(procs or []):
        _stop(proc)


def _stop(proc):
    if proc is None or proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGINT, 5.0), (signal.SIGTERM, 3.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(wait)
            return
        except subprocess.TimeoutExpired:
            continue


# ------------------------------------------------------------------------------------------- the mission


class LidarCalibration(cb.Calibration):
    def __init__(self, root, robot_id, profile, probe, cfg, policy, out_dir):
        super().__init__(root, robot_id, profile, probe, {**cfg, "camera": {"rate_hz": cfg["lidar"]["rate_hz"]}},
                         policy, out_dir)
        self.lcfg = cfg
        self.d_hat = None          # the laser frame's direction of travel of +v commands, once measured
        self.records = []          # every step record, in order

    # --- readings
    @staticmethod
    def pose(reading):
        return (reading[3][0], reading[3][1], reading[2])

    def scalar(self, ref, reading, axis):
        dx, dy, dyaw = cl.displacement(self.pose(ref), self.pose(reading))
        if axis == "w":
            return dyaw
        if self.d_hat is None:
            return math.hypot(dx, dy)
        return dx * self.d_hat[0] + dy * self.d_hat[1]

    def radius_check(self, reading):
        if self.origin is None:
            return
        dx, dy, _ = cl.displacement(self.pose(self.origin), self.pose(reading))
        if math.hypot(dx, dy) > self.p("mission.radius_m"):
            raise cb.Refused(f"the robot is {math.hypot(dx, dy):.2f} m from where it started, beyond mission.radius_m "
                             f"{self.p('mission.radius_m'):g} m (policy)")

    def clearance(self):
        scan = self.probe.latest_scan()
        if scan is None or self.probe.scan_meta is None:
            return None, None, "no scan"
        recv, ranges = scan
        stale = self.p("behavior.bumper_stale_periods") / self.lcfg["lidar"]["rate_hz"]
        if time.monotonic() - recv > stale:
            return None, None, f"the newest scan is {time.monotonic() - recv:.2f} s old"
        meta = self.probe.scan_meta
        clear, nearest, n = cl.clearance(ranges, meta["range_min"], meta["range_max"], self.lcfg["reach_m"],
                                         getattr(self, "mask", None))
        if clear is None:
            return None, "lidar_all_round", "no valid return in the scan"
        return clear, "lidar_all_round", None

    def needs_room(self, v):
        return True

    def forward_speed(self, axis, cmd):
        speed = super().forward_speed(axis, cmd)
        if axis == "w":   # a pivot sweeps the footprint's diagonal, not the axle midpoint's b / 2
            speed = speed / (self.cfg["wheel_base_m"] / 2) * self.lcfg["reach_m"]
        return speed

    def motion_of(self, ref, latest):
        dx, dy, dyaw = cl.displacement(self.pose(ref), self.pose(latest))
        return {"laser_motion": {"dx": dx, "dy": dy, "dyaw": dyaw}}

    def turn_offset(self, records, out):
        pass   # the lidar's offset comes from solve_mount over every step

    def step(self, axis, cmd, name, T=None):
        rec = super().step(axis, cmd, name, T=T)
        self.records.append(rec)
        scan, meta = self.probe.latest_scan(), self.probe.scan_meta
        if scan is not None and getattr(self, "mask", None) is not None:
            moved = cl.self_moved(self.mask, self.mask_med, scan[1], meta["range_min"], meta["range_max"],
                                  self.p("calibration.self_tol_m"))
            if moved:
                raise cb.Refused(f"step {name}: {len(moved)} near returns taken for the robot's own moved with respect "
                                 f"to the lidar (beam, start m, now m: {moved[:4]}), beyond calibration.self_tol_m "
                                 f"{self.p('calibration.self_tol_m'):g} m (policy): something stands within the body's "
                                 "reach; no overlay is written")
        return rec

    # --- phases
    def static(self):
        say("static: the scan's rate (observed)")
        t0 = time.monotonic()
        while len([t for t in self.probe.scan_times() if t >= t0]) < 10 and time.monotonic() - t0 < cb.DISCOVERY_S:
            time.sleep(0.1)
        times = [t for t in self.probe.scan_times() if t >= t0]
        if len(times) < 2:
            raise cb.Refused(f"no scans on {self.lcfg['lidar']['topic']}")
        rate = (len(times) - 1) / (times[-1] - times[0])
        scans = self.probe.recent_scans(t0)
        meta = self.probe.scan_meta
        self.mask, self.mask_med = cl.self_mask(scans, meta["range_min"], meta["range_max"], self.lcfg["reach_m"],
                                                self.p("calibration.self_share"))
        own = [i for i in range(len(self.mask)) if self.mask[i]]
        self.files = {"lidar": self.save("lidar.json", {
            "rate_hz_observed": round(rate, 3), "meta": meta, "rate_hz_body": self.lcfg["lidar"]["rate_hz"],
            "reach_m": self.lcfg["reach_m"], "reach_source": self.lcfg["reach_source"], "self_beams": own,
            "self_ranges": {str(i): round(float(self.mask_med[i]), 4) for i in own
                            if math.isfinite(self.mask_med[i])}, "scans": len(scans)})}
        say(f"  scans at {rate:.2f} Hz (body {self.lcfg['lidar']['rate_hz']:g}); reach {self.lcfg['reach_m']:g} m "
            f"({self.lcfg['reach_source']})")
        near = sorted(round(float(self.mask_med[i]), 3) for i in own if math.isfinite(self.mask_med[i]))
        say(f"  the robot's own returns: {len(own)} beams persistently nearer than the reach (ranges "
            f"{near[:1] + near[-1:] if near else []} m); left out of the room, refused if they move")

    def ramp(self, axis):
        found, data = super().ramp(axis)
        if axis == "v":
            thresh = max(self.p("calibration.noise_factor") * self.noise["v"], self.p("behavior.rest_m"))
            moved = [r for r in self.records if r["axis"] == "v" and "laser_motion" in r
                     and math.hypot(r["laser_motion"]["dx"], r["laser_motion"]["dy"]) > thresh]
            theta, spread = cl.travel_direction([(1 if r["cmd"] > 0 else -1, r["laser_motion"]["dx"],
                                                  r["laser_motion"]["dy"]) for r in moved])
            self.d_hat = (math.cos(theta), math.sin(theta))
            say(f"  laser travels along {math.degrees(theta):+.1f} deg of its frame on +v (spread "
                f"{math.degrees(spread):.1f} deg, {len(moved)} steps)")
        return found, data

    def mount(self):
        thresh_v = max(self.p("calibration.noise_factor") * self.noise["v"], self.p("behavior.rest_m"))
        straight = [(1 if r["cmd"] > 0 else -1, r["laser_motion"]["dx"], r["laser_motion"]["dy"])
                    for r in self.records if r["axis"] == "v" and "laser_motion" in r
                    and math.hypot(r["laser_motion"]["dx"], r["laser_motion"]["dy"]) > thresh_v]
        pivots = [(r["laser_motion"]["dx"], r["laser_motion"]["dy"], r["laser_motion"]["dyaw"])
                  for r in self.records if r["axis"] == "w" and "laser_motion" in r]
        cad = self.lcfg["cad"]
        try:
            m = cl.solve_mount(straight, pivots, self.lcfg["track_m"],
                               ahead_sign=None if cad is None else cad["ahead_sign"],
                               yaw_hint=self.lcfg["yaw_hint"] if cad is None else None)
        except cl.MountError as exc:
            raise cb.Refused(f"mount: {exc}") from exc
        doc = {"mount": m.__dict__, "straight": straight, "pivots": pivots, "cad": cad,
               "yaw_hint": self.lcfg["yaw_hint"]}
        self.files["mount"] = self.save("mount.json", doc)
        say(f"  mount: {m.x_m:+.4f} m ahead, {m.y_m:+.4f} m left of the axle midpoint, yaw {math.degrees(m.yaw_rad):+.2f} "
            f"deg; +v drives {'forward' if m.v_sign > 0 else 'BACKWARD'}; pivots about the "
            f"{'left' if m.pivot_side > 0 else 'right'} wheel ({m.straight_steps} straight, {m.pivot_steps} pivot "
            f"steps; spreads {math.degrees(m.yaw_spread_rad):.1f} deg, {m.offset_spread_m * 1000:.1f} mm)"
            + ("" if cad is None else f"; CAD {cad['link']} at {cad['from_axle_m']} (reported, not written)"))
        return m


def facts_of(robot_id, cal, floors, gains, mount, files, date):
    (vf, v_data), (wf, w_data) = floors["v"], floors["w"]
    gv, gw = gains["v"], gains["w"]
    b = cal.cfg["wheel_base_m"]
    f = lambda value, method, data: overlay.self_fact(value, method, data, date, robot_id)  # noqa: E731
    sid = cal.lcfg["sensor"]
    ramp = ("ramp of {axis} steps (calibration.ramp_{axis}_step_*, calibration.step_s each, through the cmd guard "
            "with its floor off; a w step is a pivot on the right wheel alone): the first command whose rest-to-rest "
            "motion on the lidar's ICP odometry (its own frame) exceeded calibration.noise_factor x ICP's standing-still "
            "noise, confirmed by repeating it")
    gain_m = ("timed steps of calibration.step_s from rest, forward/counter-clockwise and back, at levels from the floor "
              "up chosen by the response measured so far within the policy cap: gain = ICP's rest-to-rest motion (the "
              "laser's travel along its measured direction of travel, or its yaw) / (command x step), both directions")
    coast_m = ("the motion after the guard's stop, from the newest ICP reading at the stop to rest, over the speed, the "
               "mean of the axis' gain steps")
    mount_m = ("hive_agent.calib.lidar.solve_mount: the laser frame's yaw from the direction of travel of the straight "
               "steps on ICP, its offset from the pivot steps ((R(theta) - I)(p - c) about the stopped wheel), ahead / "
               "behind the axle from " + ("the emulated body's mount yaw" if cal.lcfg["cad"] is None else
                                          f"the CAD {cal.lcfg['cad']['urdf']} (only that sign)"))
    out = {
        "deadband.v_start_mps": f(vf.command, ramp.format(axis="v"), v_data),
        "deadband.w_start_radps": f(wf.command, ramp.format(axis="w"), w_data),
        "deadband.wheel_start_mps": f(round(max(vf.command, wf.command * b), 4),
                                      "max(v_start, w_start x drive.wheel_base_m): the straight floor and the wheel "
                                      "speed of the slowest pivot turn (one wheel at w x b)", v_data),
        "response.v_sign": f(mount.v_sign, "+1 when a +v step drove the base forward: the laser's direction of travel "
                                           "against the solved mount (" + mount_m + ")", files["mount"]),
        "response.w_sign": f(wf.sign, "the direction ICP saw the first moving +w ramp step turn (counter-clockwise "
                                      "about the lidar's up positive)", w_data),
        "response.v_lo_cmd_mps": f(gv["lo"]["cmd"], "the low level: the measured level nearest calibration.gain_lo_frac "
                                                    "of the way from the floor's speed to the cap", gv["data"]),
        "response.v_lo_gain": f(gv["lo"]["gain"], gain_m, gv["data"]),
        "response.v_hi_cmd_mps": f(gv["hi"]["cmd"], "the high level: the last measured level, its speed within "
                                                    "calibration.gain_hi_frac x the cap", gv["data"]),
        "response.v_hi_gain": f(gv["hi"]["gain"], gain_m, gv["data"]),
        "response.w_lo_cmd_radps": f(gw["lo"]["cmd"], "the low level (pivot turns): the measured level nearest "
                                                      "calibration.gain_lo_frac of the way from the floor's rate to the "
                                                      "cap", gw["data"]),
        "response.w_lo_gain": f(gw["lo"]["gain"], gain_m, gw["data"]),
        "response.w_hi_cmd_radps": f(gw["hi"]["cmd"], "the high level (pivot turns): the last measured level, its "
                                                      "rate within calibration.gain_hi_frac x the cap", gw["data"]),
        "response.w_hi_gain": f(gw["hi"]["gain"], gain_m, gw["data"]),
        "response.v_coast_s": f(gv["coast_s"], coast_m, gv["data"]),
        "response.w_coast_s": f(gw["coast_s"], coast_m, gw["data"]),
        f"{sid}.mount_x_m": f(round(mount.x_m, 4), mount_m, files["mount"]),
        f"{sid}.mount_y_m": f(round(mount.y_m, 4), mount_m, files["mount"]),
        f"{sid}.mount_yaw_rad": f(round(mount.yaw_rad, 4), mount_m, files["mount"]),
    }
    if gv["tau_s"] is not None:
        out["drive.motor_time_constant_s"] = f(gv["tau_s"], "first-order lag fitted to ICP's response to each straight "
                                               "gain step (hive_agent.calib.analysis.fit_lag), the median of the steps "
                                               "it fits (calibration.lag_fit_max_rel)", gv["data"])
    return out


def mission_line(robot_id, cfg, policy):
    return cb.mission_line(robot_id, cfg, policy)


def run(root, robot_id, profile, stdin, approved=False):
    """The whole mission; 0 written, 1 refused. Assumes the car's ROS environment."""
    root = Path(root)
    policy = load_policy(policy_path(root))
    cfg = lidar_config(root, robot_id, profile)
    if profile == "desktop" and not approved:
        try:
            cb.ask_go(robot_id, cfg, policy, stdin)
        except cb.Refused as exc:
            print(f"CALIBRATION: REFUSED {exc}")
            return 1
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = root / "runs" / "calib" / robot_id / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    icp = icp_up(cfg, out, policy.value("calibration.still_s"), policy.value("calibration.self_share"))
    probe = LidarProbe(cfg["lidar"]["topic"])
    floor_off = False
    code = 1
    try:
        g = cb.wait_seen(probe.guard_state, cb.DISCOVERY_S)
        if g is None:
            raise cb.Refused(f"no /hive/guard_state: start the robot's cmd guard (scripts/car_stack_up.sh --robot "
                             f"{robot_id})")
        if g[1].get("floor_mps") is not None:
            cb.restart_guard(root, robot_id, no_floor=True)
        floor_off = True
        cb.wait_guard(probe, want_floor_none=True)
        cb.wait_publisher_matched(probe)
        cal = LidarCalibration(root, robot_id, profile, probe, cfg, policy, out)
        cal.static()
        cal.wait_vo(timeout_s=30.0)    # ICP's first reading needs its first two scans and its start
        cal.still()
        v_floor = cal.ramp("v")
        w_floor = cal.ramp("w")
        gains = {"v": cal.gains("v", v_floor[0].command), "w": cal.gains("w", w_floor[0].command)}
        m = cal.mount()
        base = loader.load_body(root / "robots", robot_id, profile, with_self=False)
        date = overlay.now_iso()
        facts = facts_of(robot_id, cal, {"v": v_floor, "w": w_floor}, gains, m, cal.files, date)
        doc = overlay.build(robot_id, profile, base.digest, facts)
        cal.save("summary.json", {"overlay": doc, "elapsed_s": round(time.monotonic() - cal.t_start, 2)})
        path = overlay.write_self(root, robot_id, doc)
        say(f"wrote {path.relative_to(root)} ({len(facts)} self_measured facts, body_digest {base.digest[:12]}); raw "
            f"data {out.relative_to(root)}")
        for key, fact in facts.items():
            say(f"  {key:30s} {fact['value']}")
        code = 0
    except (cb.Refused, analysis.CalibrationError, overlay.OverlayError) as exc:
        say(f"REFUSED: {exc}")
        (out / "refused.txt").write_text(f"{exc}\n", encoding="utf-8")
        print(f"CALIBRATION: REFUSED {exc}")
    finally:
        try:
            probe.send_timed(0.0, 0.0, 0.1, int(time.time() * 1000))
        except Exception:
            pass
        probe.close()
        icp_down(icp)
        if floor_off:
            try:
                cb.restart_guard(root, robot_id, no_floor=False)
            except cb.Refused as exc:
                say(f"the guard could not be restarted with its floor: {exc}")
                code = 1
    if code == 0:
        print("CALIBRATION: WRITTEN")
    return code
