#!/usr/bin/env python3
"""Phase B3 mission: closed-loop turns and drives of one camera robot, through its AgenticROS server, each result
cross-checked by the camera itself.

    scripts/move_mission.py <robot_id> --step turn:90 --step turn:-90 --step drive:0.5 [--out DIR] [--no-crosscheck]

The desktop profile first prints one line

    MISSION REQUEST: <id> <the steps> v<=<cap> w<=<cap> <budget> s r<=<radius> m — hand near the power switch (the
    cars have no cmd_vel timeout)

and waits for "go" on stdin (rule 9); inside the mission nothing else is asked. Then:

    calibration  hive_agent.calib.overlay.calibration_due: a missing calibration, one older than calibration.max_age_h
                 (policy) or from another body_digest reruns scripts/calibrate.py's mission by itself, inside the same
                 request (rule 9, B3 item 5)
    steps        each step is hive_agent.act.behavior.run through the robot's AgenticROS server (the instance's own
                 client: ros2_service_call /hive/behavior/start, ros2_subscribe_once /hive/behavior/state); the behaviour
                 node (perception_up.sh) runs it closed-loop on visual odometry with the depth bumper
    cross-check  the camera's own measurement of the same motion (hive_agent.calib.crosscheck), from frames recorded
                 in the car's domain during the step: a turn by the feature homography's yaw chained over consecutive
                 frames, a drive by the change of the depth's distance to what the image centre sees (a wall ahead)

Prints the cross-check table (VO achieved | camera | difference) and writes runs/b3/mission_<stamp>/ (or --out):
mission.json, and each step's recorded frames (frames_<i>_<kind>.npz: colour, registered depth, K). Needs
perception_up.sh <id>, the guard, and the car's rosbridge (laptop: emulators_up.sh; desktop:
car_bridges_up.sh). Last line: MISSION: DONE | REFUSED <why>. Exit status: 0 done (every step ended), 1 refused or
a step did not end.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_DEFAULT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT_DEFAULT / "hive_agent"), str(ROOT_DEFAULT / "hive_car_stack")]

import calibrate  # noqa: E402
import fleet  # noqa: E402
from hive_agent.act import behavior as behavior_port  # noqa: E402
from hive_agent.body import loader  # noqa: E402
from hive_agent.calib import crosscheck, frames  # noqa: E402
from hive_agent.calib.behavior import behavior_config  # noqa: E402
from hive_agent.policy import load_policy, policy_path  # noqa: E402

ENV_MARK = "HIVE_MOVE_MISSION_ENV"
WALL_BAND_FRAC = 0.2         # the centred fifth of the depth image's width, every row: "what is straight ahead"
WALL_FRAMES = 5              # depth frames averaged before and after a drive (the median of their distances)


def say(text):
    print(f"[mission] {text}", flush=True)


def parse_step(text):
    kind, _, value = text.partition(":")
    if kind not in behavior_port.ARG:
        raise argparse.ArgumentTypeError(f"a step is turn:<deg> or drive:<m>, got {text!r}")
    try:
        return kind, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a step is turn:<deg> or drive:<m>, got {text!r}") from None


class Recorder:
    """Colour frames, registered depth and camera_info of the car's domain, kept with their arrival times."""

    def __init__(self, color_topic, depth_topic, info_topic):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CameraInfo, Image
        from hive_agent.perception.core import decode_image, depth_to_metres
        self.rclpy, self._decode, self._depth_m = rclpy, decode_image, depth_to_metres
        rclpy.init(args=[])
        self.node = rclpy.create_node(f"hive_move_mission_{os.getpid()}")
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.lock = threading.Lock()
        self.color, self.depth, self.info = [], [], None
        self.recording = False
        self.node.create_subscription(Image, color_topic, self._on_color, qos)
        self.node.create_subscription(Image, depth_topic, self._on_depth, qos)
        self.node.create_subscription(CameraInfo, info_topic, self._on_info, qos)
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        try:
            self.executor.spin()
        except Exception:
            pass

    def _on_color(self, msg):
        if not self.recording:
            return
        rgb = self._decode(msg.data, msg.encoding, msg.width, msg.height, msg.step, bool(msg.is_bigendian))
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.color.append((stamp, rgb))

    def _on_depth(self, msg):
        raw = self._decode(msg.data, msg.encoding, msg.width, msg.height, msg.step, bool(msg.is_bigendian))
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.depth.append((time.monotonic(), self._depth_m(raw, msg.encoding), stamp))
            del self.depth[:-120]

    def _on_info(self, msg):
        with self.lock:
            self.info = list(msg.k)

    def start(self):
        with self.lock:
            self.color = []
        self.recording = True

    def stop(self):
        """(colour frames, the registered depth nearest each frame's stamp) recorded since start()."""
        self.recording = False
        with self.lock:
            colour, depths = list(self.color), list(self.depth)
        paired = [min(depths, key=lambda d: abs(d[2] - stamp))[1] if depths else None for stamp, _ in colour]
        return [rgb for _, rgb in colour], (paired if depths else None)

    def recent_depths(self, n, after=None):
        with self.lock:
            items = [d for t, d, _ in self.depth if after is None or t >= after]
        return items[-n:]

    def close(self):
        self.executor.shutdown()
        self.thread.join(2.0)   # the spin thread ends before the node goes (else: "terminate called")
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def wall_distance(rec, cfg, policy, after=None, wait_s=calibrate.DISCOVERY_S):
    up = frames.up_from_pitch_roll(cfg["self"]["camera"]["pitch_down_deg"], cfg["self"]["camera"]["roll_deg"])
    end = time.monotonic() + wait_s
    while time.monotonic() < end and (rec.info is None or len(rec.recent_depths(WALL_FRAMES, after)) < WALL_FRAMES):
        time.sleep(0.05)
    found = [crosscheck.wall_distance(d, rec.info, up, cfg["self"]["camera"]["height_m"],
                                      band_frac=WALL_BAND_FRAC,
                                      floor_clear_m=policy.value("perception.freespace.floor_clear_m"),
                                      min_points=policy.value("crosscheck.min_inliers"))
             for d in rec.recent_depths(WALL_FRAMES, after)]
    good = sorted(w.distance_m for w in found if w.distance_m is not None)
    if not good:
        return None, (found[-1].why if found else "no depth frame")
    return good[len(good) // 2], None


def save_frames(path, images, depths, k):
    """The step's recorded colour frames, their paired registered depth (m) and K, for an offline cross-check."""
    import numpy as np
    if not images:
        return None
    arrays = {"color": np.stack(images), "k": np.asarray(k if k is not None else [], dtype=float)}
    if depths and all(d is not None for d in depths):
        arrays["depth"] = np.stack(depths).astype(np.float32)
    np.savez_compressed(path, **arrays)
    return str(path)


async def run_steps(root, robot_id, profile, steps, cfg, policy, rec, timeout_s, out=None):
    from hive_agent.core.instance import default_car_factory
    body = loader.load_body(root / "robots", robot_id, profile)
    log_dir = root / "runs" / "b3" / "agenticros"
    log_dir.mkdir(parents=True, exist_ok=True)
    factory = default_car_factory(root, robot_id, profile, body, log_dir, os.environ)
    up = frames.up_from_pitch_roll(cfg["self"]["camera"]["pitch_down_deg"], cfg["self"]["camera"]["roll_deg"])
    rows = []
    async with factory() as car:
        for kind, value in steps:
            row = {"step": f"{kind}:{value:g}", "kind": kind, "target": value}
            before, why_before = (wall_distance(rec, cfg, policy) if (rec and kind == "drive") else (None, None))
            if rec:
                rec.start()
            t_start = time.monotonic()
            try:
                final = await behavior_port.run(car, kind, value, timeout_s=timeout_s)
            except behavior_port.BehaviorRefused as exc:
                final = {"status": "refused", "reason": f"{exc.code}: {exc}", "mode": None, "achieved": None}
            except TimeoutError as exc:
                final = {"status": "timeout", "reason": str(exc), "mode": None, "achieved": None}
            await asyncio.sleep(policy.value("calibration.rest_s"))
            images, depths = rec.stop() if rec else ([], None)
            if rec and out is not None:
                row["frames"] = save_frames(out / f"frames_{len(rows)}_{kind}.npz", images, depths, rec.info)
            row.update(status=final.get("status"), reason=final.get("reason"), mode=final.get("mode"),
                       achieved=final.get("achieved"), corrections=final.get("corrections"),
                       bumper=final.get("bumper"), elapsed_s=round(time.monotonic() - t_start, 2))
            if rec and kind == "turn" and rec.info is not None:
                check = crosscheck.homography_yaw(images, rec.info, up, policy.value("crosscheck.min_inliers"),
                                                  depths=depths, r_axis=cfg["self"]["camera"]["mount_x_m"])
                row["camera"] = crosscheck.angle_deg(check.yaw_rad)
                row["camera_method"] = (f"feature homography yaw over {check.pairs} frame pairs ({check.refined_pairs} "
                                        "refined by depth and the self-measured camera offset from the turn axis; "
                                        f"weakest {check.min_inliers} inliers)"
                                        + ("" if check.failed_pair is None else f"; pair {check.failed_pair} failed"))
            elif rec and kind == "drive":
                after, why_after = wall_distance(rec, cfg, policy, after=time.monotonic() - 0.01)
                row["wall_before_m"], row["wall_after_m"] = before, after
                row["camera"] = None if before is None or after is None else round(before - after, 4)
                row["camera_method"] = ("depth change to the wall ahead (median of the central column band's points "
                                        "above the floor, along the floor track of the optical axis)"
                                        + (f"; {why_before or why_after}" if row["camera"] is None else ""))
            if row.get("camera") is not None and row["achieved"] is not None:
                row["difference"] = round(row["achieved"] - row["camera"], 4 if kind == "drive" else 2)
            rows.append(row)
            say(f"{row['step']:12s} {row['status']:10s} {row.get('mode') or '-':11s} VO {row['achieved']} | camera "
                f"{row.get('camera')} | diff {row.get('difference')} ({row.get('reason') or ''})")
    return rows


def table(rows):
    lines = ["| step | status | mode | VO achieved | camera cross-check | VO - camera | method |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        unit = "deg" if r["kind"] == "turn" else "m"
        lines.append(f"| {r['step']} | {r['status']}{' (' + r['reason'] + ')' if r.get('reason') else ''} | "
                     f"{r.get('mode') or '-'} | {r['achieved']} {unit} | {r.get('camera')} {unit} | "
                     f"{r.get('difference')} | {r.get('camera_method', '-')} |")
    return "\n".join(lines)


def mission_line(robot_id, steps, cfg, policy):
    caps = cfg["caps"]
    what = " ".join(f"{k}:{v:g}" for k, v in steps)
    return (f"MISSION REQUEST: {robot_id} {what} (calibrate first if due) v<={caps['v_max_mps']:g} "
            f"w<={caps['w_max_radps']:g} {policy.value('mission.time_budget_s'):g} s r<={policy.value('mission.radius_m'):g}"
            " m — hand near the power switch (the cars have no cmd_vel timeout)")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="move_mission.py", description="HIVE Phase B3 turn / drive mission.")
    parser.add_argument("robot_id")
    parser.add_argument("--step", action="append", type=parse_step, required=True)
    parser.add_argument("--root", default=str(ROOT_DEFAULT))
    parser.add_argument("--out")
    parser.add_argument("--no-crosscheck", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        profile = fleet.resolve_profile(os.environ, root / ".env")
        cfg = behavior_config(root, args.robot_id, profile)
        policy = load_policy(policy_path(root))
    except Exception as exc:
        print(f"MISSION: REFUSED {exc}")
        return 1
    if os.environ.get(ENV_MARK) != args.robot_id:
        ws = os.environ.get("HIVE_WS", str(Path.home() / "hive_ws"))
        cmd = (f"source {root}/scripts/ros_env.sh {args.robot_id} >&2 || exit 1; set +u; source {ws}/install/setup.bash; "
               "command -v node >/dev/null || source ~/.nvm/nvm.sh >/dev/null 2>&1; "  # the AgenticROS server's node
               f"export {ENV_MARK}={args.robot_id} {calibrate.ENV_MARK}={args.robot_id}; exec "
               f"{root / '.venv' / 'bin' / 'python'} {Path(__file__).resolve()} "
               + " ".join(f"'{a}'" for a in argv))
        os.execvp("bash", ["bash", "-c", cmd])
    if profile == "desktop":
        print(mission_line(args.robot_id, args.step, cfg, policy), flush=True)
        line = sys.stdin.readline()
        if line.strip() != "go":
            print(f"MISSION: REFUSED no \"go\" (got {line.strip()!r}): nothing moved")
            return 1
    if not cfg["calibrated"]:
        say(f"calibration due ({cfg['due']}): calibrating inside this mission")
        if calibrate.run(root, args.robot_id, profile, approved=True) != 0:
            print("MISSION: REFUSED the calibration did not write an overlay")
            return 1
        cfg = behavior_config(root, args.robot_id, profile)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = Path(args.out) if args.out else root / "runs" / "b3" / f"mission_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    from perception_params import build as perception_build
    pparams = perception_build(root, args.robot_id, profile, with_detector=False)
    relay = pparams["vo"]["relay"]   # the perception node's local copy: no third reader over the car's Wi-Fi
    rec = None if args.no_crosscheck else Recorder(relay["color"], relay["depth"], relay["info"])
    budget = policy.value("mission.time_budget_s")
    try:
        rows = asyncio.run(run_steps(root, args.robot_id, profile, args.step, cfg, policy, rec, budget, out))
    finally:
        if rec:
            rec.close()
    doc = {"schema": "hive.b3-mission.v1", "robot_id": args.robot_id, "profile": profile, "stamp": stamp,
           "calibration": {"body_digest": cfg["body_digest"], "self": cfg["self"]}, "steps": rows,
           "evidence": "emulated (laptop)" if profile == "laptop" else "hardware (desktop)"}
    (out / "mission.json").write_text(json.dumps(doc, indent=1, default=float) + "\n", encoding="utf-8")
    print(table(rows))
    say(f"wrote {out / 'mission.json'}")
    ended = all(r["status"] in behavior_port.ENDED for r in rows)
    print("MISSION: DONE" if ended else "MISSION: DONE (a step did not end)")
    return 0 if ended else 1


if __name__ == "__main__":
    sys.exit(main())
