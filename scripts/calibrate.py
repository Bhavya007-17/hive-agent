#!/usr/bin/env python3
"""Phase B3 self-calibration of one robot with a camera, depth and a drive: a mission (rule 9).

    scripts/calibrate.py <robot_id> [--root DIR] [--if-due]

The robot measures its own response with its own sensors; nobody is asked for a number and nothing is written from
a commanded value. Needs, on this machine in the car's domain: the robot's cmd guard (scripts/car_stack_up.sh) and
perception_up.sh (perception state, the visual odometry /hive/vo/odom). The desktop profile first prints

    MISSION REQUEST: <id> self-calibration v<=<cap> w<=<cap> <budget> s r<=<radius> m — hand near the power switch
    (the cars have no cmd_vel timeout)

and waits for a line "go" on stdin; the laptop's emulated robot needs no request. Inside the mission:

    guard     a guard with a floor is restarted without one for the ramps (scripts/car_stack_down.sh / _up.sh
              --robot <id> --no-floor; refused when the car stack holds other robots), and with the new floor after
    static    the colour camera's intrinsics (observed, camera_info); the floor plane (self_measured, the median of
              calibration.floor_fits perception floor fits): camera height, pitch and roll
    still     VO's standing-still noise over calibration.still_s
    ramps     +v then +w steps of calibration.step_s through the guard's /hive/cmd_vel_timed, each from rest, rising by
              calibration.ramp_v_step_mps / ramp_w_step_radps up to the caps: the first command VO saw move beyond
              calibration.noise_factor x its noise, confirmed by the next, is the floor; its direction is the sign of
              +v / +w; each moving step is driven back
    gains     one step at each of two levels (calibration.gain_lo_frac / gain_hi_frac of the way from the floor to the
              cap) per axis and direction: gain = rest-to-rest motion / (command x step); the motor lag tau of each
              step (first-order fit); the coast after the stop seen from the newest VO reading at the stop
    bumper    a forward step needs the depth's clearance ahead >= calibration.margin_m + twice its expected travel,
              and is stopped (a timed zero) if the clearance falls under the margin during it
A VO reading lost (or none within behavior.vo_stale_periods frame periods) during any dynamic step aborts: no overlay
is written. Otherwise robots/<id>.self.yaml is written (hive_agent.calib.overlay: validated, body loads with it) and
the raw data stays under runs/calib/<id>/<stamp>/.

--if-due: exit 0 at once (CALIBRATION: FRESH) when hive_agent.calib.overlay.calibration_due finds the overlay good.
Last line: CALIBRATION: WRITTEN | FRESH | REFUSED <why>. Exit status: 0 written or fresh, 1 refused, 2 usage.
"""
from __future__ import annotations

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
ROOT_DEFAULT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT_DEFAULT / "hive_agent"), str(ROOT_DEFAULT / "hive_car_stack")]

import fleet  # noqa: E402
from hive_agent.body import loader  # noqa: E402
from hive_agent.calib import analysis, frames, overlay  # noqa: E402
from hive_agent.calib.behavior import behavior_config  # noqa: E402
from hive_agent.policy import load_policy, policy_path  # noqa: E402

ENV_MARK = "HIVE_CALIBRATE_ENV"
VO_TOPIC, PERCEPTION_TOPIC, GUARD_TOPIC = "/hive/vo/odom", "/hive/perception/state", "/hive/guard_state"
TIMED_TOPIC = "/hive/cmd_vel_timed"
LOST_COVARIANCE = 9999.0
# B3, found at the real car: Fast DDS discovery over the car's static peers took longer than the 1.5 s first waited
# (the guard's state not yet seen: refused, nothing moved). Every first reading is waited for up to this long.
DISCOVERY_S = 15.0


class Refused(Exception):
    pass


class RoomRefused(Refused):
    """A forward step that would not fit the depth bumper's clearance (no motion was sent)."""


def say(text):
    print(f"[calibrate] {text}", flush=True)


# ------------------------------------------------------------------------------------------- ROS side


class Probe:
    """The calibration's view of the car's domain: VO readings, perception states, guard states, camera_info, and
    the guard's timed input. rclpy spins in a thread of its own; everything is read under a lock."""

    def __init__(self, info_topic):
        import rclpy
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo
        from std_msgs.msg import String
        self.rclpy, self._String = rclpy, String
        rclpy.init(args=[])
        self.node = rclpy.create_node(f"hive_calibrate_{os.getpid()}")
        sensor = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT,
                            durability=DurabilityPolicy.VOLATILE)
        guard = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                           history=HistoryPolicy.KEEP_LAST, depth=10)
        self.lock = threading.Lock()
        self.vo = []            # (stamp, recv monotonic, R (3x3 list), p, lost)
        self.states = []        # (recv monotonic, perception state dict)
        self.guard = None       # (recv, guard state dict)
        self.info = None
        self.node.create_subscription(Odometry, VO_TOPIC, self._on_vo, sensor)
        self.node.create_subscription(String, PERCEPTION_TOPIC, self._on_state, 10)
        self.node.create_subscription(String, GUARD_TOPIC, self._on_guard, guard)
        self.node.create_subscription(CameraInfo, info_topic, self._on_info, sensor)
        self.timed = self.node.create_publisher(String, TIMED_TOPIC, guard)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except Exception:  # shutdown
            pass

    def _on_vo(self, msg):
        q, p = msg.pose.pose.orientation, msg.pose.pose.position
        lost = msg.pose.covariance[0] >= LOST_COVARIANCE or (q.x == q.y == q.z == q.w == 0.0)
        rot = None if lost else frames.quat_to_rot(q.x, q.y, q.z, q.w).tolist()
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.vo.append((stamp, time.monotonic(), rot, (p.x, p.y, p.z), bool(lost)))
            del self.vo[:-3000]

    def _on_state(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.states.append((time.monotonic(), data))
            del self.states[:-500]

    def _on_guard(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.guard = (time.monotonic(), data)

    def _on_info(self, msg):
        with self.lock:
            self.info = {"width": msg.width, "height": msg.height, "k": list(msg.k), "d": list(msg.d),
                         "distortion_model": msg.distortion_model, "frame_id": msg.header.frame_id}

    def vo_since(self, t):
        with self.lock:
            return [r for r in self.vo if r[1] >= t]

    def latest_vo(self):
        with self.lock:
            return self.vo[-1] if self.vo else None

    def states_since(self, t):
        with self.lock:
            return [s for s in self.states if s[0] >= t]

    def latest_state(self):
        with self.lock:
            return self.states[-1] if self.states else None

    def guard_state(self):
        with self.lock:
            return self.guard

    def send_timed(self, v, w, duration_s, seq):
        self.timed.publish(self._String(data=json.dumps({"v": float(v), "w": float(w), "duration_s": float(duration_s),
                                                          "seq": int(seq)})))

    def close(self):
        self.executor.shutdown()
        self.thread.join(2.0)   # the spin thread ends before the node goes (else: "terminate called", a core dump)
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


# ------------------------------------------------------------------------------------------- the mission


class Calibration:
    def __init__(self, root, robot_id, profile, probe, cfg, policy, out_dir):
        self.root, self.robot_id, self.profile, self.probe = root, robot_id, profile, probe
        self.cfg, self.policy, self.out = cfg, policy, out_dir
        self.p = lambda key: policy.value(key)  # noqa: E731
        self.rate_hz = cfg["camera"]["rate_hz"]
        self.vo_stale_s = self.p("behavior.vo_stale_periods") / self.rate_hz
        self.seq = int(time.time() * 1000)
        self.up = None
        self.origin = None      # (R, p) of the first VO reading: the radius check
        self.t_start = time.monotonic()
        self.log = []
        self.speeds = {"v": [], "w": []}   # (|command|, achieved |speed|) of every step that moved

    def save(self, name, data):
        path = self.out / name
        path.write_text(json.dumps(data, indent=1, default=float) + "\n", encoding="utf-8")
        return str(path.relative_to(self.root))

    def check_budget(self):
        if time.monotonic() - self.t_start > self.p("mission.time_budget_s"):
            raise Refused(f"over the mission time budget mission.time_budget_s {self.p('mission.time_budget_s'):g} s "
                          "(policy)")

    # --- readings
    def wait_vo(self, timeout_s=DISCOVERY_S):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            r = self.probe.latest_vo()
            if r is not None and not r[4] and time.monotonic() - r[1] <= self.vo_stale_s:
                return r
            time.sleep(0.05)
        r = self.probe.latest_vo()
        raise Refused("VO dropout: no fresh, tracking VO reading on /hive/vo/odom" + ("" if r is None else
                      f" (newest {time.monotonic() - r[1]:.2f} s old, lost {r[4]})"))

    def scalar(self, ref, reading, axis):
        """The step scalar of a reading against the reference reading: metres forward or radians CCW."""
        r0, p0 = ref[2], ref[3]
        if axis == "v":
            return frames.floor_motion(r0, p0, reading[2], reading[3], self.up)[0]
        return frames.yaw_between(r0, reading[2], self.up)

    def radius_check(self, reading):
        if self.origin is None:
            return
        f, l_, _ = frames.floor_motion(self.origin[2], self.origin[3], reading[2], reading[3], self.up)
        if math.hypot(f, l_) > self.p("mission.radius_m"):
            raise Refused(f"the robot is {math.hypot(f, l_):.2f} m from where it started, beyond mission.radius_m "
                          f"{self.p('mission.radius_m'):g} m (policy)")

    def clearance(self):
        """(clear_m from the body's front or the camera, basis, why-not) of the newest perception state."""
        st = self.probe.latest_state()
        if st is None:
            return None, None, "no perception state"
        recv, state = st
        stale = self.p("behavior.bumper_stale_periods") / self.p("perception.state_hz")
        if time.monotonic() - recv > stale:
            return None, None, f"the perception state is {time.monotonic() - recv:.2f} s old"
        basis = self.cfg["bumper"]["basis"]
        free = state.get("free") or {}
        part = free.get("corridor") if basis == "corridor" else free.get("view")
        if state.get("error") or not (state.get("floor") or {}).get("ok") or not part:
            return None, basis, state.get("error") or "no floor fit / clearance in the state"
        return part["clear_m"] - (self.cfg["bumper"]["front_offset_m"] or 0.0), basis, None

    # --- one step
    def forward_speed(self, axis, cmd):
        """The forward speed (m/s) a step of command cmd is expected at: the fastest measured step of the axis
        scaled up through zero to |cmd| (from the largest measured command at or below it: overestimates for a
        car with a minimum PWM, exact for a linear one); before any measured step at or below, the speed cap. A w
        step (a pivot) creeps forward at its rate x b / 2."""
        b = self.cfg["wheel_base_m"]
        below = [(c, a) for c, a in self.speeds[axis] if c <= abs(cmd) + 1e-9]
        if below:
            speed = max(a * abs(cmd) / c for c, a in below)
        else:
            speed = self.cfg["caps"]["v_max_mps" if axis == "v" else "w_max_radps"]
        return speed if axis == "v" else speed * b / 2

    def turn_cap(self, cmd):
        """The longest turn step (s) of command cmd: its expected rotation (forward_speed's rate) within
        calibration.max_turn_step_deg, never under calibration.min_step_s (policy)."""
        rate = self.forward_speed("w", cmd) / (self.cfg["wheel_base_m"] / 2)
        return max(self.p("calibration.min_step_s"), math.radians(self.p("calibration.max_turn_step_deg")) / rate)

    def largest_fitting(self, axis):
        """The largest command whose expected speed (forward_speed) still leaves calibration.min_step_s of room in
        the bumper's clearance now; None when nothing has been measured or the bumper is blind."""
        clear, _, why = self.clearance()
        if why or not self.speeds[axis]:
            return None
        allowed = (clear - self.p("calibration.margin_m")) / (2 * self.p("calibration.min_step_s"))
        if axis == "w":
            allowed /= self.cfg["wheel_base_m"] / 2      # a pivot creeps forward at its rate x b / 2
        return allowed / max(a / c for c, a in self.speeds[axis])

    def room(self, axis, cmd, name):
        """The duration of a forward step: calibration.step_s, cut so that the predicted travel (forward_speed x T)
        and as much again for the coast stay within the depth bumper's clearance less calibration.margin_m
        (policy). Refused when that leaves under calibration.min_step_s (RoomRefused) or the bumper is blind."""
        margin = self.p("calibration.margin_m")
        clear, basis, why = self.clearance()
        if why:
            raise Refused(f"step {name}: a forward step with the depth bumper blind: {why}")
        speed = self.forward_speed(axis, cmd)
        T = min(self.p("calibration.step_s"), (clear - margin) / (2 * speed))
        if T < self.p("calibration.min_step_s"):
            raise RoomRefused(f"step {name}: {clear:.3f} m clear ({basis}) leaves no room for a forward step at "
                              f"{speed:.3f} m/s expected: (clear - calibration.margin_m {margin:g}) / (2 x speed) = "
                              f"{max(T, 0):.2f} s < calibration.min_step_s {self.p('calibration.min_step_s'):g} s")
        return round(T, 3), clear

    def step(self, axis, cmd, name, T=None):
        """One timed step from rest: returns the step record (samples, displacement at rest, coast, lag fit). A
        forward step's duration comes from room() unless given (a step back retraces the step before it)."""
        self.check_budget()
        margin = self.p("calibration.margin_m")
        ref = self.wait_vo()
        # a w step is a pivot on the right wheel alone (the left one stopped): the robot's slowest turn, half an
        # in-place turn's; positive turns counter-clockwise and creeps forward, negative retraces it
        v, w = (cmd, 0.0) if axis == "v" else pivot_twist(cmd, self.cfg["wheel_base_m"])
        forward = self.needs_room(v)
        given = T is not None
        if forward and T is None:
            T, clear = self.room(axis, cmd, name)
            if T < self.p("calibration.step_s"):
                say(f"  {name}: {clear:.3f} m clear: a {T:g} s step")
        T = self.p("calibration.step_s") if T is None else T
        if axis == "w" and not given and T > self.turn_cap(cmd):
            # B3, the real camera car: one 0.5 s pivot at its slowest command turned 0.84 rad, faced the corridor's
            # wall and VO lost track on the next step
            T = round(self.turn_cap(cmd), 3)
            say(f"  {name}: a {T:g} s step (calibration.max_turn_step_deg)")
        self.seq += 1
        seq = self.seq
        t_pub = time.monotonic()
        wall_pub = time.time()
        self.probe.send_timed(v, w, T, seq)
        t_stop = t_pub + T
        stopped_by_bumper = False
        while time.monotonic() < t_stop:
            if forward:
                clear, _, why = self.clearance()
                if why or clear < margin:
                    self.seq += 1
                    self.probe.send_timed(0.0, 0.0, 0.1, self.seq)   # a timed zero ends the move at once
                    t_stop, stopped_by_bumper = time.monotonic(), True
                    say(f"step {name}: bumper stop ({why or f'clearance {clear:.3f} m < margin {margin:g} m'})")
                    break
            time.sleep(0.02)
        guard = self.probe.guard_state()
        rest = self.wait_rest(ref, axis, t_stop, name)
        readings = self.probe.vo_since(t_pub - 1.0)
        lost = [r for r in readings if r[1] >= t_pub and r[4]]
        gaps = [b[1] - a[1] for a, b in zip(readings, readings[1:]) if b[1] >= t_pub]
        if lost or (gaps and max(gaps) > self.vo_stale_s):
            raise Refused(f"step {name}: VO dropout during the step ({len(lost)} lost readings, largest gap "
                          f"{max(gaps) if gaps else 0:.2f} s > {self.vo_stale_s:.2f} s): no overlay is written")
        good = [r for r in readings if not r[4]]
        samples = [{"stamp": r[0], "recv": r[1] - t_pub, "s": self.scalar(ref, r, axis)} for r in good]
        d = rest["value"]
        received = [(r[1], self.scalar(ref, r, axis)) for r in good if r[1] >= ref[1]]
        coast = analysis.coast(d, received, t_stop)
        if abs(d) > (self.p("behavior.rest_m") if axis == "v" else math.radians(self.p("behavior.rest_deg"))):
            self.speeds[axis].append((abs(cmd), abs(d) / T))   # a step that moved: what forward_speed() scales
        record = {"name": name, "axis": axis, "cmd": cmd, "duration_s": T, "seq": seq, "wall_pub": wall_pub,
                  "t_stop_rel": t_stop - t_pub, "bumper_stop": stopped_by_bumper, "displacement": d,
                  "rest": rest, "coast": coast, "samples": samples,
                  "guard_last": None if guard is None else guard[1].get("last"),
                  "ref_stamp": ref[0]}
        latest = self.probe.latest_vo()
        if latest is not None and not latest[4]:
            self.radius_check(latest)
            record.update(self.motion_of(ref, latest))
        return record

    def needs_room(self, v):
        """A step whose twist has forward speed v needs the depth bumper's room (the camera looks ahead only)."""
        return v * self.sign_guess("v") > 0

    def motion_of(self, ref, latest):
        """The step's motion of the sensor from ref to the newest reading, kept in the step record."""
        f, l_, _ = frames.floor_motion(ref[2], ref[3], latest[2], latest[3], self.up)
        return {"camera_motion": {"forward": f, "left": l_, "yaw": frames.yaw_between(ref[2], latest[2], self.up)}}

    def sign_guess(self, axis):
        return getattr(self, f"{axis}_sign", 1)

    def wait_rest(self, ref, axis, t_stop, name):
        """Wait until VO shows no drift over calibration.rest_s after the stop (analysis.settled: the medians of
        the window's halves within the threshold); the rest value is the median of that window. The threshold is the larger of calibration.noise_factor x the
        standing-still noise and the behaviours' rest (behavior.rest_m / rest_deg, policy): VO jitters more after a
        move than standing still at the start (seen: 3 x 0.0002 rad never reached after a fast turn)."""
        rest_s, limit = self.p("calibration.rest_s"), self.p("calibration.settle_max_s")
        floor = self.p("behavior.rest_m") if axis == "v" else math.radians(self.p("behavior.rest_deg"))
        thresh = max(self.p("calibration.noise_factor") * self.noise[axis], floor)
        end = t_stop + limit
        while time.monotonic() < end:
            time.sleep(0.05)
            newest = self.probe.latest_vo()
            if newest is None or newest[4] or time.monotonic() - newest[1] > self.vo_stale_s:
                raise Refused(f"step {name}: VO dropout while waiting for rest (newest reading "
                              f"{'none' if newest is None else ('lost' if newest[4] else f'{time.monotonic() - newest[1]:.2f} s old')}"
                              f", stale after {self.vo_stale_s:.2f} s): no overlay is written")
            if time.monotonic() < t_stop + rest_s:
                continue
            window = [r for r in self.probe.vo_since(time.monotonic() - rest_s) if not r[4]]
            if len(window) < 2 or window[-1][0] - window[0][0] < rest_s * 0.5:
                continue
            vals = [self.scalar(ref, r, axis) for r in window]
            if analysis.settled(vals, thresh):
                ordered = sorted(vals)
                return {"value": ordered[len(ordered) // 2], "readings": len(vals), "after_stop_s":
                        round(time.monotonic() - t_stop, 3), "spread": max(vals) - min(vals), "threshold": thresh}
        raise Refused(f"step {name}: not at rest within calibration.settle_max_s {limit:g} s after the stop")

    # --- phases
    def static(self):
        say("static: camera intrinsics (observed) and the floor plane (self_measured)")
        wait_seen(lambda: self.probe.info, DISCOVERY_S)
        if self.probe.info is None:
            raise Refused("no camera_info on the registered depth's info topic")
        k = self.probe.info["k"]
        hfov = math.degrees(2 * math.atan(self.probe.info["width"] / 2 / k[0]))
        n = int(self.p("calibration.floor_fits"))
        t0 = time.monotonic()
        while len([s for s in self.probe.states_since(t0) if (s[1].get("floor") or {}).get("ok")]) < n:
            if time.monotonic() - t0 > 30:
                break
            time.sleep(0.1)
        states = [s[1].get("floor") or {} for s in self.probe.states_since(t0)]
        plane = analysis.floor_plane(states, n)
        self.up = frames.up_from_normal(plane.normal)
        info = {**self.probe.info, "hfov_deg": round(hfov, 3)}
        self.files = {"camera_info": self.save("camera_info.json", info),
                      "floor": self.save("floor.json", {"plane": plane.__dict__, "fits": states})}
        say(f"  camera_info {info['width']}x{info['height']} fx {k[0]:.2f} hfov {hfov:.2f} deg; floor: height "
            f"{plane.height_m} m pitch {plane.pitch_down_deg} deg roll {plane.roll_deg} deg over {plane.fits} fits "
            f"(spread {plane.spread_height_m} m, {plane.spread_deg} deg)")
        return plane

    def still(self):
        say(f"still: VO noise over calibration.still_s {self.p('calibration.still_s'):g} s")
        ref = self.wait_vo()
        self.origin = ref
        time.sleep(self.p("calibration.still_s"))
        readings = [r for r in self.probe.vo_since(ref[1]) if not r[4]]
        if any(r[4] for r in self.probe.vo_since(ref[1])):
            raise Refused("VO dropout: VO lost while standing still")
        self.noise = {"v": analysis.still_noise([self.scalar(ref, r, "v") for r in readings]),
                      "w": analysis.still_noise([self.scalar(ref, r, "w") for r in readings])}
        self.files["still"] = self.save("still.json", {"noise": self.noise, "readings": len(readings)})
        say(f"  noise {self.noise['v'] * 1000:.3f} mm, {math.degrees(self.noise['w']):.4f} deg over {len(readings)} "
            "readings")

    def ramp(self, axis):
        cap = self.cfg["caps"]["v_max_mps" if axis == "v" else "w_max_radps"]
        step = self.p(f"calibration.ramp_{axis}_step_{'mps' if axis == 'v' else 'radps'}")
        factor = self.p("calibration.noise_factor")
        say(f"ramp {axis}: steps of {step:g} up to the cap {cap:g}")
        steps, records = [], []
        cmd, i = step, 0
        found = None
        # a step moved when beyond calibration.noise_factor x VO's standing-still noise AND beyond the behaviours' rest
        # (behavior.rest_m / rest_deg): on the emulator a pivot below the floor "moved" 0.0006 rad of VO yaw jitter,
        # twice in a row, and gave a false floor (w 0.15, sign -1)
        rest = self.p("behavior.rest_m") if axis == "v" else math.radians(self.p("behavior.rest_deg"))
        noise = max(self.noise[axis], rest / factor)
        while cmd <= cap + 1e-9:
            rec = self.step(axis, round(cmd, 4), f"ramp_{axis}_{i}")
            records.append(rec)
            steps.append((rec["cmd"], rec["displacement"]))
            moved = analysis.moved(rec["displacement"], noise, factor)
            say(f"  {axis}={rec['cmd']:g}: moved {rec['displacement']:+.4f} {'m' if axis == 'v' else 'rad'}"
                f"{' (beyond noise)' if moved else ''}")
            if moved:
                back = self.step(axis, -rec["cmd"], f"ramp_{axis}_{i}_back", T=rec["duration_s"])
                records.append(back)
            found = analysis.ramp_floor(steps, noise, factor)
            if found is not None:
                break
            # the first command that moved is confirmed by repeating it (A1: the first yes, confirmed), not by the next
            # one up: the real camera car moved at 0.23 m/s on 0.01 m/s, and a step up was predicted too fast for
            # the room; a repeat that does not move goes on up the ramp
            if not (moved and (len(steps) < 2 or steps[-2][0] != rec["cmd"])):
                cmd += step
            i += 1
        data = self.save(f"ramp_{axis}.json", {"steps": steps, "records": records, "noise": self.noise[axis],
                                               "noise_used": noise, "factor": factor})
        if found is None:
            raise Refused(f"ramp {axis}: no command up to the cap {cap:g} moved the robot beyond VO's noise")
        setattr(self, f"{axis}_sign", found.sign)
        say(f"  floor {axis} {found.command:g}, sign {found.sign:+d}")
        return found, data

    def measure_level(self, axis, cmd, label, records):
        """One level: a step forward / counter-clockwise and its step back (the same duration); (mean gain,
        achieved speed)."""
        sign = getattr(self, f"{axis}_sign")
        per = []
        T = None
        for direction in (1, -1):
            c = direction * sign * cmd          # direction +1: forward / counter-clockwise
            rec = self.step(axis, c, f"gain_{axis}_{label}_{'pos' if direction > 0 else 'neg'}", T=T)
            T = rec["duration_s"]
            d = rec["displacement"]
            if (d > 0) != (direction > 0):
                raise Refused(f"gain step {rec['name']}: moved {d:+.4f} against the measured sign")
            g = analysis.gain(d, cmd, T)
            fit = analysis.fit_lag([s["stamp"] for s in rec["samples"]], [s["s"] for s in rec["samples"]],
                                   self._stamp_at(rec), T, d, tau_max_s=self.p("calibration.lag_max_s"),
                                   t0_window_s=self.p("calibration.lag_window_s"))
            rec.update(gain=g, lag=fit.__dict__, coast_s=abs(rec["coast"]) / (abs(d) / T))
            records.append(rec)
            per.append(rec)
            say(f"  {axis} {label} {c:+g}: moved {d:+.4f}, gain {g:.3f} ({g * cmd:.3f} achieved), tau "
                f"{fit.tau_s:.3f} s (rms {fit.rms:.4f}), coast {rec['coast']:+.4f} = {rec['coast_s']:.3f} s")
        gain = sum(r["gain"] for r in per) / 2
        return gain, gain * cmd

    def gains(self, axis, floor):
        """Levels from the floor up, each command chosen by the response measured so far so that the robot's speed
        stays within the policy cap (analysis.next_level): the caps bound what the robot does, not only what it is
        told (the real camera car moved at 14 x a 0.01 m/s command). lo is the level nearest calibration.gain_lo_frac
        of the way from the floor's speed to the cap, hi the last one."""
        cap = self.cfg["caps"]["v_max_mps" if axis == "v" else "w_max_radps"]
        records, levels = [], []
        cmd = floor
        room_note = None
        while cmd is not None:
            try:
                gain, achieved = self.measure_level(axis, cmd, f"l{len(levels)}", records)
            except RoomRefused as exc:
                if not levels:
                    raise
                room_note = f"levels stopped at {levels[-1]['cmd']:g}: {exc}"
                say(f"  {room_note}")
                break
            levels.append({"cmd": round(cmd, 4), "gain": round(gain, 4), "achieved": round(achieved, 4)})
            if len(levels) == 1 and achieved > cap:
                raise Refused(f"{axis}: the slowest command ({cmd:g}) already moves the robot at {achieved:.3f}, above "
                              f"the cap {cap:g} (policy): no level is within the cap")
            cmd = analysis.next_level(levels, cap, cap * self.p("calibration.gain_hi_frac"),
                                      self.p("calibration.gain_step_factor"))
            fits = self.largest_fitting(axis)
            if cmd is not None and fits is not None and cmd > fits:
                # shrink the next level to one the room takes (expected speed scaled through zero: pessimistic)
                smaller = round(fits, 4)
                cmd = smaller if smaller > levels[-1]["cmd"] * 1.05 else None
                if cmd is None:
                    room_note = f"levels stopped at {levels[-1]['cmd']:g}: no larger command fits the room"
                    say(f"  {room_note}")
        if len(levels) < 2:
            raise Refused(f"{axis}: one level only ({levels[0]}): no second level within the cap {cap:g}")
        lo, hi = analysis.pick_levels(levels, cap, self.p("calibration.gain_lo_frac"))
        out = {"lo": {"cmd": lo["cmd"], "gain": lo["gain"]}, "hi": {"cmd": hi["cmd"], "gain": hi["gain"]},
               "levels": levels, "room": room_note}
        out["coast_s"] = round(sum(r["coast_s"] for r in records) / len(records), 4)
        if axis == "w":
            self.turn_offset(records, out)
        # the lag is the median over the steps the first-order model fits (residual within calibration.lag_fit_max_rel
        # of the step's motion); badly fitted steps (a short or late pulse, measured on the emulator up to 36 %) left out
        # (or within calibration.noise_factor x VO's standing-still noise: the real camera car's VO jitters +-1 cm at
        # rest and spikes 5 cm as a step starts, so no 6-10 cm step there fits within 10 %). With no such step the lag
        # is not written (nothing unmeasured goes into the overlay); the behaviours then stop on VO's own rate.
        bound = lambda r: max(self.p("calibration.lag_fit_max_rel") * abs(r["displacement"]),  # noqa: E731
                              self.p("calibration.noise_factor") * self.noise[axis])
        good = [r for r in records if r["lag"]["rms"] <= bound(r)]
        taus = sorted(r["lag"]["tau_s"] for r in good)
        out["tau_s"] = round(taus[len(taus) // 2], 4) if taus else None
        out["tau_fits"] = f"{len(good)} of {len(records)}"
        if not taus:
            say(f"  {axis}: no step fits a first-order lag (residuals "
                f"{[round(r['lag']['rms'], 4) for r in records]}): the motor lag is not written")
        say(f"  {axis} levels {[(l['cmd'], l['achieved']) for l in levels]}: lo {lo['cmd']:g}, hi {hi['cmd']:g}")
        out["data"] = self.save(f"gains_{axis}.json", {"levels": levels, "records": records, "summary": dict(out)})
        return out

    def turn_offset(self, records, out):
        """The camera's offset ahead of the axle midpoint from the pivot gain steps (out["mount_x_m"])."""
        # a pivot on the right wheel turns about the left wheel, b / 2 to the left of the axle midpoint; a camera m
        # ahead of the midpoint then moves m sin(turn) + b / 2 (1 - cos(turn)) to the left (the cross-check uses it)
        half = self.cfg["wheel_base_m"] / 2
        rs = sorted((r["camera_motion"]["left"] - half * (1 - math.cos(r["camera_motion"]["yaw"])))
                    / math.sin(r["camera_motion"]["yaw"]) for r in records
                    if "camera_motion" in r and abs(math.sin(r["camera_motion"]["yaw"])) > 0.1)
        if not rs:
            raise Refused("no turn step turned far enough to measure the camera's offset from the turn axis")
        out["mount_x_m"] = round(rs[len(rs) // 2], 4)
        say(f"  camera {out['mount_x_m']:+.4f} m ahead of the axle midpoint (median of {len(rs)} turn steps)")

    @staticmethod
    def _stamp_at(rec):
        """The command time on the readings' clock: the wall time of the publish. The frame stamps are the camera
        driver's clock (the emulator's: this machine's; the real car's: NTP-synced, B1/CAM measured ms), and the
        fit's start window calibration.lag_window_s absorbs the offset and the command's delay."""
        return rec["wall_pub"]


# ------------------------------------------------------------------------------------------- car stack


def pivot_twist(w, wheel_base):
    """The twist of a pivot on the right wheel alone at turn command w: v = w b / 2, so the left wheel's
    v - w b / 2 is 0 and the right wheel runs at w b (forward for w > 0: counter-clockwise)."""
    return w * wheel_base / 2, w


def car_stack_robots(root):
    env = Path(root) / "runs" / "car_stack" / "current.env"
    if not env.exists():
        return []
    for line in env.read_text().splitlines():
        if line.startswith("CAR_STACK_GROUPS="):
            return [entry.split(":", 1)[1] for entry in line.split("=", 1)[1].strip('"').split() if ":" in entry]
    return []


def restart_guard(root, robot_id, no_floor):
    others = [r for r in car_stack_robots(root) if r != robot_id]
    if others:
        raise Refused(f"the car stack also runs {', '.join(others)}: calibrate restarts the guard of {robot_id} only "
                      "when it runs alone (scripts/car_stack_down.sh, then car_stack_up.sh --robot "
                      f"{robot_id})")
    subprocess.run(["bash", str(Path(root) / "scripts" / "car_stack_down.sh")], capture_output=True, text=True)
    args = ["bash", str(Path(root) / "scripts" / "car_stack_up.sh"), "--robot", robot_id] + (["--no-floor"] if no_floor
                                                                                             else [])
    done = subprocess.run(args, capture_output=True, text=True)
    last = (done.stdout.strip().splitlines() or [""])[-1]
    if "CAR STACK: UP" not in last:
        raise Refused(f"car stack restart ({'no floor' if no_floor else 'floor from the overlay'}) failed: "
                      f"{done.stdout[-600:]} {done.stderr[-300:]}")
    floor = [line for line in done.stdout.splitlines() if line.startswith(robot_id)]
    say(f"guard restarted {'without a floor' if no_floor else 'with the overlay floor'}: {floor[-1] if floor else ''}")


def wait_seen(read, timeout_s, sleep=time.sleep, clock=time.monotonic):
    """The first non-None read() within timeout_s (discovery of a remote car's topics takes seconds), else None."""
    end = clock() + timeout_s
    while True:
        value = read()
        if value is not None or clock() >= end:
            return value
        sleep(0.1)


def wait_guard(probe, want_floor_none, timeout_s=DISCOVERY_S):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        g = probe.guard_state()
        if g is not None and time.monotonic() - g[0] < 1.0:
            floor = g[1].get("floor_mps")
            if (floor is None) == want_floor_none and g[1].get("mode") not in ("override", "estop"):
                return g[1]
        time.sleep(0.1)
    g = probe.guard_state()
    raise Refused(f"guard not ready (want floor {'off' if want_floor_none else 'on'}): "
                  f"{None if g is None else json.dumps(g[1])[:300]}")


def wait_publisher_matched(probe, timeout_s=DISCOVERY_S):
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if probe.timed.get_subscription_count() >= 1:
            return
        time.sleep(0.05)
    raise Refused(f"no subscriber on {TIMED_TOPIC}: the cmd guard does not listen")


# ------------------------------------------------------------------------------------------- main


def mission_line(robot_id, cfg, policy):
    caps = cfg["caps"]
    return (f"MISSION REQUEST: {robot_id} self-calibration v<={caps['v_max_mps']:g} w<={caps['w_max_radps']:g} "
            f"{policy.value('mission.time_budget_s'):g} s r<={policy.value('mission.radius_m'):g} m — hand near the "
            "power switch (the cars have no cmd_vel timeout)")


def ask_go(robot_id, cfg, policy, stdin=sys.stdin):
    print(mission_line(robot_id, cfg, policy), flush=True)
    line = stdin.readline()
    if line.strip() != "go":
        raise Refused(f"no \"go\" (got {line.strip()!r}): nothing moved")


def facts_of(robot_id, plane, floors, gains, files, date):
    """The overlay facts of one calibration (every value measured, with its method and raw data)."""
    (vf, v_data), (wf, w_data) = floors["v"], floors["w"]
    gv, gw = gains["v"], gains["w"]
    wheel_base = floors["wheel_base_m"]
    f = lambda value, method, data: overlay.self_fact(value, method, data, date, robot_id)  # noqa: E731
    floor_m = ("the depth's floor plane: the median of calibration.floor_fits RANSAC floor fits of the perception "
               "node (hive_agent.perception.depth)")
    ramp = ("ramp of {axis} steps (calibration.ramp_{axis}_step_*, calibration.step_s each, through the cmd guard "
            "with its floor off; a w step is a pivot on the right wheel alone): the first command whose rest-to-rest "
            "motion on visual odometry exceeded calibration.noise_factor x VO's standing-still noise, confirmed by "
            "the next step")
    gain_m = ("timed steps of calibration.step_s from rest, forward/counter-clockwise and back, at levels from the floor "
              "up, each chosen by the response measured so far so that the speed stays within the policy cap: gain = "
              "VO's rest-to-rest motion / (command x step), the mean of both directions")
    coast_m = ("the motion after the guard's stop, from the newest VO reading received at the stop to rest, over "
               "the speed (rest-to-rest motion / step), the mean of the four gain steps of the axis")
    return {
        "camera.mount_z_m": f(plane.height_m, "camera height = the floor plane's distance from the optical centre; " + floor_m,
                              files["floor"]),
        "camera.pitch_down_deg": f(plane.pitch_down_deg, "asin(-n_z) of the floor normal n in the optical frame; "
                                   + floor_m, files["floor"]),
        "camera.roll_deg": f(plane.roll_deg, "atan2(n_x, -n_y) of the floor normal n in the optical frame; " + floor_m,
                             files["floor"]),
        "deadband.v_start_mps": f(vf.command, ramp.format(axis="v"), v_data),
        "deadband.w_start_radps": f(wf.command, ramp.format(axis="w"), w_data),
        "deadband.wheel_start_mps": f(round(max(vf.command, wf.command * wheel_base), 4),
                                      "max(v_start, w_start x drive.wheel_base_m): the straight floor and the wheel "
                                      "speed of the slowest pivot turn (one wheel at w x b)", v_data),
        "response.v_sign": f(vf.sign, "the direction VO saw the first moving +v ramp step go (forward = the optical "
                                      "axis's floor track)", v_data),
        "response.w_sign": f(wf.sign, "the direction VO saw the first moving +w ramp step turn (counter-clockwise "
                                      "about the floor's up positive)", w_data),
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
        **({} if gv["tau_s"] is None else {"drive.motor_time_constant_s": f(
            gv["tau_s"], "first-order lag fitted to VO's response to each straight gain step "
            "(hive_agent.calib.analysis.fit_lag), the median of the steps it fits (calibration.lag_fit_max_rel)",
            gv["data"])}),
        "camera.mount_x_m": f(gw["mount_x_m"], "the camera's offset ahead of the axle midpoint: from its sideways "
                                               "motion on VO in each pivot gain step about the left wheel, (left - b/2 "
                                               "(1 - cos theta)) / sin theta, the median", gw["data"]),
    }


def run(root, robot_id, profile, stdin=sys.stdin, approved=False):
    """The whole mission; returns 0 written, 1 refused. Assumes the car's ROS environment. approved: inside a mission
    whose MISSION REQUEST already had its "go" (scripts/move_mission.py, B3 item 5): no second request."""
    policy = load_policy(policy_path(root))
    cfg = behavior_config(root, robot_id, profile)
    if profile == "desktop" and not approved:
        try:
            ask_go(robot_id, cfg, policy, stdin)
        except Refused as exc:
            print(f"CALIBRATION: REFUSED {exc}")
            return 1
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = root / "runs" / "calib" / robot_id / stamp
    out.mkdir(parents=True, exist_ok=True)
    from perception_params import build as perception_build
    pparams = perception_build(root, robot_id, profile, with_detector=False)
    probe = Probe(pparams["vo"]["relay"]["info"])   # the perception node's local copy (one Wi-Fi reader)
    floor_off = False
    code = 1
    try:
        g = wait_seen(probe.guard_state, DISCOVERY_S)
        if g is None:
            raise Refused("no /hive/guard_state: start the robot's cmd guard (scripts/car_stack_up.sh --robot "
                          f"{robot_id})")
        if g[1].get("floor_mps") is not None:
            restart_guard(root, robot_id, no_floor=True)
        floor_off = True
        wait_guard(probe, want_floor_none=True)
        wait_publisher_matched(probe)
        cal = Calibration(root, robot_id, profile, probe, cfg, policy, out)
        plane = cal.static()
        cal.still()
        v_floor = cal.ramp("v")
        w_floor = cal.ramp("w")
        gains = {"v": cal.gains("v", v_floor[0].command), "w": cal.gains("w", w_floor[0].command)}
        base = loader.load_body(root / "robots", robot_id, profile, with_self=False)
        date = overlay.now_iso()
        facts = facts_of(robot_id, plane, {"v": v_floor, "w": w_floor, "wheel_base_m": cfg["wheel_base_m"]}, gains,
                         cal.files, date)
        doc = overlay.build(robot_id, profile, base.digest, facts)
        cal.save("summary.json", {"overlay": doc, "elapsed_s": round(time.monotonic() - cal.t_start, 2)})
        path = overlay.write_self(root, robot_id, doc)
        say(f"wrote {path.relative_to(root)} ({len(facts)} self_measured facts, body_digest {base.digest[:12]}); raw "
            f"data {out.relative_to(root)}")
        for key, fact in facts.items():
            say(f"  {key:30s} {fact['value']}")
        code = 0
    except (Refused, analysis.CalibrationError, overlay.OverlayError) as exc:
        say(f"REFUSED: {exc}")
        (out / "refused.txt").write_text(f"{exc}\n", encoding="utf-8")
        print(f"CALIBRATION: REFUSED {exc}")
    finally:
        try:
            probe.send_timed(0.0, 0.0, 0.1, int(time.time() * 1000))  # wall ms: above every seq used before
        except Exception:
            pass
        probe.close()
        if floor_off:
            try:
                restart_guard(root, robot_id, no_floor=False)
            except Refused as exc:
                say(f"the guard could not be restarted with its floor: {exc}")
                code = 1
    if code == 0:
        print("CALIBRATION: WRITTEN")
    return code


def reexec_in_car_env(root, robot_id, argv):
    """Run this script again inside `source scripts/ros_env.sh <id>` + the workspace install (stdin kept)."""
    ws = os.environ.get("HIVE_WS", str(Path.home() / "hive_ws"))
    py = str(root / ".venv" / "bin" / "python")
    cmd = (f"source {root}/scripts/ros_env.sh {robot_id} >&2 || exit 1; set +u; source {ws}/install/setup.bash; "
           f"export {ENV_MARK}={robot_id}; exec {py} {Path(__file__).resolve()} " + " ".join(argv))
    os.execvp("bash", ["bash", "-c", cmd])


def is_lidar_body(root, robot_id, profile):
    """B5: a body with a lidar and a drive but no camera calibrates on its lidar (scripts/calibrate_lidar.py)."""
    body = loader.load_body(Path(root) / "robots", robot_id, profile)
    kinds = {getattr(s, "kind", None) for s in body.model.sensors}
    return "lidar" in kinds and not kinds & {"camera", "depth"}


def main_lidar(root, args, argv, profile):
    import calibrate_lidar
    try:
        cfg = calibrate_lidar.lidar_config(root, args.robot_id, profile)
    except (calibrate_lidar.LidarConfigError, calibrate_lidar.cl.MountError) as exc:
        print(f"CALIBRATION: REFUSED {exc}")
        return 1
    if args.if_due and cfg["calibrated"]:
        print(f"CALIBRATION: FRESH ({args.robot_id}, body_digest {cfg['body_digest'][:12]})")
        return 0
    if cfg["due"]:
        say(f"calibration due: {cfg['due']}")
    if os.environ.get(ENV_MARK) != args.robot_id:
        reexec_in_car_env(root, args.robot_id, argv)
    return calibrate_lidar.run(root, args.robot_id, profile, sys.stdin)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="calibrate.py", description="HIVE Phase B3 self-calibration (a mission).")
    parser.add_argument("robot_id")
    parser.add_argument("--root", default=str(ROOT_DEFAULT))
    parser.add_argument("--if-due", action="store_true", help="exit 0 at once when the calibration is not due")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        profile = fleet.resolve_profile(os.environ, root / ".env")
        if is_lidar_body(root, args.robot_id, profile):
            return main_lidar(root, args, argv, profile)
        cfg = behavior_config(root, args.robot_id, profile)
    except Exception as exc:
        print(f"calibrate.py: REFUSED: {exc}", file=sys.stderr)
        print(f"CALIBRATION: REFUSED {exc}")
        return 1
    if args.if_due and cfg["calibrated"]:
        print(f"CALIBRATION: FRESH ({args.robot_id}, body_digest {cfg['body_digest'][:12]})")
        return 0
    if cfg["due"]:
        say(f"calibration due: {cfg['due']}")
    if os.environ.get(ENV_MARK) != args.robot_id:
        reexec_in_car_env(root, args.robot_id, argv)
    return run(root, args.robot_id, profile)


if __name__ == "__main__":
    sys.exit(main())
