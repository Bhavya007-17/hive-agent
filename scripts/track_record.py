#!/usr/bin/env python3
"""Record the observer's scans with emulator truth for the track core's unit tests (phase A10, docs/TRACKING.md).

A test harness: it reads emulator truth and moves emulated cars with set_pose (scripts/emu_ctl.py's control
channel), which no agent ever does. It needs the laptop emulators up (scripts/emulators_up.sh) and the tracked
car's cmd guard (scripts/car_stack_up.sh --robot <tracked>): the drives go through the guard's /hive/cmd_vel_timed,
never straight to /cmd_vel (rule 5).

    track_record.py --out FILE [--observer ID --tracked ID --decoy ID] [--only NAME]...

Segments (the scenes are in SCENES, the drives in DRIVES): each static scene sets the poses, waits for the cars to
settle and keeps SCANS_PER_SCENE scans; each drive sets the start poses, then sends its legs through the guard while
it records. Every segment keeps the observer's scans (the tick's wall time = stamp + scan_time, since the emulator
stamps a scan scan_time before its tick), the truth stream (each sample with the wall time it arrived) and the
tracked car's /cmd_vel (the guard's output, with arrival wall times).

Output: gzip JSON, schema hive.track-recording.v1. Exit status: 0 done, 1 failed, 2 usage.
"""
import argparse
import gzip
import json
import math
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "hive_car_emulator"))
if str(ROOT / "hive_agent") not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, str(ROOT / "hive_agent"))

import fleet  # noqa: E402
from hive_agent.act.agenticros import SeqSource  # noqa: E402

SCHEMA = "hive.track-recording.v1"
OBSERVER, TRACKED, DECOY = "lidar_01", "gripper_01", "camera_01"  # isolation-ok: a laptop test harness
OBSERVER_POSE = (2.6, 1.6, math.pi / 2)  # the parking pose docs/TRACKING.md picks in work_area
SCANS_PER_SCENE = 4
SETTLE_S = 0.6
TIMED_TOPIC = "/hive/cmd_vel_timed"
TIMED_CHUNK_S = 2.5
FAR = {DECOY: (1.8, 2.5, 0.0)}  # the decoy's own parking pose when a scene does not name it
# name: {car: (x, y, yaw)}; the observer stays at OBSERVER_POSE
SCENES = {
    "south_1m": {TRACKED: (2.6, 0.6, 0.0)},
    "south_1m_diag": {TRACKED: (2.6, 0.6, math.pi / 4)},
    "corridor_east_1m": {TRACKED: (3.4, 1.0, math.pi / 2)},
    "dropoff_2m": {TRACKED: (0.55, 0.55, 0.0)},
    "corridor_mid_1_5m": {TRACKED: (1.5, 0.55, 0.0)},
    "corridor_far_2_4m": {TRACKED: (0.6, 0.4, math.pi)},
    "pickup_1m": {TRACKED: (3.4, 2.05, math.pi / 2)},
    "west_2m_yaw": {TRACKED: (0.8, 1.2, 2.0)},
    "hidden_behind_crate": {TRACKED: (2.6, 2.5, 0.0)},
    "decoy_beside": {TRACKED: (1.5, 0.55, 0.0), DECOY: (1.5, 0.85, 0.0)},
    "decoy_ahead": {TRACKED: (1.5, 0.55, 0.0), DECOY: (2.2, 0.55, 0.0)},
}
# name: (start poses, legs (v, w, seconds))
DRIVES = {
    "drive_corridor_east": ({TRACKED: (0.55, 0.55, 0.0)}, ((0.2, 0.0, 10.0),)),
    "drive_arc": ({TRACKED: (0.6, 0.5, 0.0)}, ((0.2, 0.0, 2.0), (0.2, 0.5, 2.5), (0.2, -0.5, 2.5))),
    "drive_corridor_north": ({TRACKED: (3.4, 0.7, math.pi / 2)}, ((0.18, 0.0, 7.0), (0.0, 1.5, 1.5))),
    "drive_behind_crate": ({TRACKED: (2.1, 2.45, 0.0)}, ((0.2, 0.0, 5.0),)),
}


class _Domain:
    """One rclpy context in one ROS domain with its own executor thread."""

    def __init__(self, domain_id, name):
        import rclpy
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor

        self.context = Context()
        rclpy.init(context=self.context, domain_id=domain_id, args=[])
        self.node = rclpy.create_node(name, context=self.context, enable_rosout=False,
                                      start_parameter_services=False)
        self._executor = SingleThreadedExecutor(context=self.context)
        self._executor.add_node(self.node)
        self._thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._thread.start()

    def close(self):
        self._executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()


class Recorder:
    def __init__(self, observer_domain, tracked_domain):
        from geometry_msgs.msg import Twist
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String

        self._lock = threading.Lock()
        self._scans, self._cmds, self._on = [], [], False
        self.obs = _Domain(observer_domain, "track_record_observer")
        self.trk = _Domain(tracked_domain, "track_record_tracked")
        self.obs.node.create_subscription(LaserScan, "/scan", self._on_scan, 10)
        self.trk.node.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self._timed = self.trk.node.create_publisher(String, TIMED_TOPIC, 10)
        self._string = String
        self._seqs = SeqSource()  # the instance's wall-ms seqs: the guard refuses one below a seq it accepted

    def _on_scan(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        record = {"tick_wall": stamp + msg.scan_time, "angle_min": msg.angle_min,
                  "angle_increment": msg.angle_increment, "range_min": msg.range_min, "range_max": msg.range_max,
                  "ranges": [round(r, 4) if math.isfinite(r) else -1.0 for r in msg.ranges]}
        with self._lock:
            if self._on:
                self._scans.append(record)

    def _on_cmd(self, msg):
        with self._lock:
            if self._on:
                self._cmds.append({"arrival": time.time(), "v": msg.linear.x, "w": msg.angular.z})

    def start(self):
        with self._lock:
            self._scans, self._cmds, self._on = [], [], True

    def stop(self):
        with self._lock:
            self._on = False
            return self._scans, self._cmds

    def scan_count(self):
        with self._lock:
            return len(self._scans)

    def timed(self, v, w, seconds):
        payload = {"v": float(v), "w": float(w), "duration_s": float(seconds), "seq": self._seqs.next()}
        self._timed.publish(self._string(data=json.dumps(payload)))

    def close(self):
        self.obs.close()
        self.trk.close()


def _truth_thread(ctl, out, stop):
    def run():
        while not stop.is_set():
            for sample in ctl.stream(1.0, 20.0):
                out.append({"arrival": time.time(), "t": sample["t"],
                            "cars": {cid: {k: c[k] for k in ("x", "y", "yaw", "v_left", "v_right")}
                                     for cid, c in sample["cars"].items()}})
                if stop.is_set():
                    break
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _place(ctl, poses):
    """set_pose for every named car; the others it moves out of the way are set back to their FAR pose first."""
    wanted = {OBSERVER: OBSERVER_POSE, **{car: FAR[car] for car in FAR if car not in poses}, **poses}
    # the tracked car first to a corner nobody uses, so no set_pose overlaps on the way
    ctl.call("set_pose", car=TRACKED, x=3.75, y=0.25, yaw=0.0)
    for car in (DECOY, OBSERVER, TRACKED):
        if car in wanted:
            x, y, yaw = wanted[car]
            ctl.call("set_pose", car=car, x=x, y=y, yaw=yaw)


def record(args):
    from hive_car_emulator.control_client import EmulatorControl

    data = fleet.load_fleet(ROOT / "fleet.laptop.yaml")
    domains = {r["id"]: r["domain_id"] for r in data["robots"]}
    rec = Recorder(domains[OBSERVER], domains[TRACKED])
    segments = []
    try:
        with EmulatorControl(data["emulator_control_domain_id"]) as ctl:
            ctl.call("clear_faults")
            names = list(SCENES) + list(DRIVES)
            for name in names:
                if args.only and name not in args.only:
                    continue
                truth, stop = [], threading.Event()
                if name in SCENES:
                    _place(ctl, SCENES[name])
                    time.sleep(SETTLE_S)
                    thread = _truth_thread(ctl, truth, stop)
                    rec.start()
                    deadline = time.monotonic() + 5.0
                    while rec.scan_count() < SCANS_PER_SCENE and time.monotonic() < deadline:
                        time.sleep(0.02)
                    kind, legs = "static", []
                else:
                    poses, legs = DRIVES[name]
                    _place(ctl, poses)
                    time.sleep(SETTLE_S)
                    thread = _truth_thread(ctl, truth, stop)
                    rec.start()
                    time.sleep(0.5)
                    for v, w, seconds in legs:
                        end = time.monotonic() + seconds
                        while True:
                            left = end - time.monotonic()
                            if left <= 0.05:
                                break
                            rec.timed(v, w, min(TIMED_CHUNK_S + 0.3, left))
                            time.sleep(min(TIMED_CHUNK_S, left))
                    time.sleep(1.2)
                    kind = "drive"
                scans, cmds = rec.stop()
                stop.set()
                thread.join(timeout=3.0)
                segments.append({"name": name, "kind": kind, "legs": [list(leg) for leg in legs],
                                 "scans": scans, "truth": truth, "cmd": cmds})
                print(f"segment {name}: {len(scans)} scans, {len(truth)} truth, {len(cmds)} cmd", flush=True)
            _place(ctl, {TRACKED: (0.55, 0.55, 0.0), DECOY: FAR[DECOY]})
            ctl.call("set_pose", car=OBSERVER, x=0.55, y=1.5, yaw=0.0)
    finally:
        rec.close()
    doc = {"schema": SCHEMA, "observer": OBSERVER, "tracked": TRACKED, "decoy": DECOY,
           "observer_pose": list(OBSERVER_POSE), "evidence": "emulated", "segments": segments}
    with gzip.open(args.out, "wt") as handle:
        json.dump(doc, handle, separators=(",", ":"))
    print(f"wrote {args.out}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args(argv)
    unknown = [n for n in args.only if n not in SCENES and n not in DRIVES]
    if unknown:
        parser.error(f"no segment {unknown}")
    return record(args)


if __name__ == "__main__":
    sys.exit(main())
