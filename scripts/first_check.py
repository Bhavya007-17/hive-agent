#!/usr/bin/env python3
"""Phase B5 FIRST CHECK, before any tracking code: how many of an observer's scan points land on a car the person
placed, per scan. Read only: nothing moves and nothing is sent to any car (no MISSION REQUEST).

    scripts/first_check.py <observer_id> background [--root DIR]
        the scene without the car (the person keeps it out of the observer's view): first_check.background_s of
        scans (policy) -> the background (hive_car_stack.scan_change: per beam the nearest typical return, the
        measured range noise)
    scripts/first_check.py <observer_id> record --label L [--root DIR]
        after the person placed the car and stepped away: first_check.record_s of scans (policy); every new return
        (nearer than the background by max(first_check.fg_tol_m, calibration.noise_factor x the measured noise))
        clustered per scan, clusters joined across the scans into objects (first_check.join_m); per object the
        points it showed in each scan, its range and bearing as the observer's own lidar measured them
    scripts/first_check.py <observer_id> report [--root DIR]
        the table of every record against the newest background

Nobody types a distance: the range is the lidar's. Raw scans and results: runs/calib/<observer_id>/first_check/
<background stamp>/ (background.npz/json, <label>.npz/json). Runs in the observer's domain (re-executes itself
inside scripts/ros_env.sh <observer_id>). Last line: FIRST CHECK: ... ; exit 0 done, 1 refused, 2 usage.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT_DEFAULT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT_DEFAULT / "hive_agent"), str(ROOT_DEFAULT / "hive_car_stack")]

import fleet  # noqa: E402
from hive_agent.body import loader  # noqa: E402
from hive_agent.policy import PolicyError, load_policy, policy_path  # noqa: E402
from hive_car_stack import scan_change as sc  # noqa: E402

ENV_MARK = "HIVE_FIRST_CHECK_ENV"
DISCOVERY_S = 15.0
LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,40}$")
SHOW = 8


class Refused(Exception):
    pass


def say(text):
    print(f"[first_check] {text}", flush=True)


def lidar_facts(root, robot_id, profile):
    body = loader.load_body(Path(root) / "robots", robot_id, profile)
    kinds = [s for s in body.model.sensors if getattr(s, "kind", None) == "lidar"]
    if not kinds:
        raise Refused(f"{robot_id} has no lidar")
    sid = kinds[0].id
    topic = body.facts.get(f"{sid}.topic")
    if topic is None or not topic.value:
        raise Refused(f"{robot_id}: {sid}.topic is unknown")
    return sid, topic.value


def record_scans(topic, seconds):
    """(scans, meta) of `seconds` of LaserScan on topic after the first one (DISCOVERY_S to see it)."""
    import rclpy
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import LaserScan
    rclpy.init(args=[])
    node = rclpy.create_node(f"hive_first_check_{os.getpid()}")
    got = []
    meta = {}

    def on_scan(msg):
        if not meta:
            meta.update(angle_min=msg.angle_min, angle_increment=msg.angle_increment, range_min=msg.range_min,
                        range_max=msg.range_max, frame_id=msg.header.frame_id, beams=len(msg.ranges))
        got.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, time.time(),
                    np.array(msg.ranges, dtype=np.float32)))

    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(LaserScan, topic, on_scan, qos)
    try:
        end = time.monotonic() + DISCOVERY_S
        while not got and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not got:
            raise Refused(f"no scan on {topic} within {DISCOVERY_S:g} s")
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    beams = {len(r) for _, _, r in got}
    if len(beams) != 1:
        raise Refused(f"scans of different lengths {sorted(beams)}: cannot compare beams")
    return got, meta


def save_scans(path, got, meta):
    np.savez_compressed(path, stamps=np.array([g[0] for g in got]), recv=np.array([g[1] for g in got]),
                        ranges=np.stack([g[2] for g in got]), meta=json.dumps(meta))


def load_scans(path):
    data = np.load(path)
    return list(data["ranges"]), json.loads(str(data["meta"]))


def out_root(root, robot_id):
    return Path(root) / "runs" / "calib" / robot_id / "first_check"


def newest_background(root, robot_id):
    dirs = sorted(d for d in out_root(root, robot_id).glob("*") if (d / "background.npz").exists())
    if not dirs:
        raise Refused(f"no background yet: scripts/first_check.py {robot_id} background")
    return dirs[-1]


def analyse(bg_scans, bg_meta, scans, meta, policy):
    if meta["beams"] != bg_meta["beams"] or abs(meta["angle_increment"] - bg_meta["angle_increment"]) > 1e-9:
        raise Refused("the record's beams are not the background's: record a new background")
    wrap = abs(abs(meta["angle_increment"]) * meta["beams"] - 2 * np.pi) < 2 * abs(meta["angle_increment"])
    bg = sc.background(bg_scans, bg_meta["range_min"], bg_meta["range_max"], wrap=wrap)
    tol = sc.tolerance(bg, policy.value("first_check.fg_tol_m"), policy.value("calibration.noise_factor"))
    per = [sc.scan_objects(bg, r, meta["angle_min"], meta["angle_increment"], meta["range_min"], meta["range_max"],
                           tol) for r in scans]
    obs = sc.objects(per, policy.value("first_check.join_m"))
    return bg, tol, obs


def object_doc(ob):
    return {"range_m": round(ob.range_m, 3), "bearing_deg": round(ob.bearing_deg, 1),
            "centroid_laser": [round(ob.centroid[0], 3), round(ob.centroid[1], 3)],
            "presence": round(ob.presence, 3), "diameter_m": round(ob.diameter_m, 3), "points": ob.stats,
            "per_scan": list(ob.per_scan)}


def headline(label, obs):
    if not obs:
        return f"FIRST CHECK: {label}: NONE (no new return in any scan)"
    o = obs[0]
    s = o.stats
    return (f"FIRST CHECK: {label}: object at {o.range_m:.2f} m, bearing {o.bearing_deg:+.1f} deg (lidar): points per "
            f"scan median {s['median']:g} (min {s['min']}, max {s['max']}), seen in {s['scans_seen']}/{s['scans']} "
            f"scans, >= 2 points in {s['scans_ge2']}/{s['scans']}")


def cmd_background(root, robot_id, profile, policy):
    _, topic = lidar_facts(root, robot_id, profile)
    secs = policy.value("first_check.background_s")
    say(f"background: {secs:g} s of {topic} (first_check.background_s, policy); keep the car out of view")
    got, meta = record_scans(topic, secs)
    out = out_root(root, robot_id) / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    save_scans(out / "background.npz", got, meta)
    bg = sc.background([g[2] for g in got], meta["range_min"], meta["range_max"])
    doc = {"robot_id": robot_id, "profile": profile, "topic": topic, "scans": len(got), "meta": meta,
           "noise_m": round(bg.noise_m, 4), "valid_share_median": round(float(np.median(bg.valid_share)), 3),
           "rate_hz": round((len(got) - 1) / (got[-1][1] - got[0][1]), 2) if len(got) > 1 else None}
    (out / "background.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    say(f"{len(got)} scans, {meta['beams']} beams, {doc['rate_hz']} Hz, range noise {bg.noise_m * 1000:.1f} mm "
        f"(1.4826 x MAD), beams returning {doc['valid_share_median']:.0%} (median)")
    print(f"FIRST CHECK: BACKGROUND {out.relative_to(root)}")
    return 0


def cmd_record(root, robot_id, profile, policy, label):
    if not LABEL_RE.match(label):
        raise Refused(f"label {label!r}: letters, digits, '_.-' only")
    bgdir = newest_background(root, robot_id)
    if (bgdir / f"{label}.npz").exists():
        raise Refused(f"{label} is already recorded in {bgdir.name}")
    _, topic = lidar_facts(root, robot_id, profile)
    secs = policy.value("first_check.record_s")
    say(f"record {label}: {secs:g} s of {topic} (first_check.record_s, policy) against background {bgdir.name}")
    got, meta = record_scans(topic, secs)
    save_scans(bgdir / f"{label}.npz", got, meta)
    bg_scans, bg_meta = load_scans(bgdir / "background.npz")
    bg, tol, obs = analyse(bg_scans, bg_meta, [g[2] for g in got], meta, policy)
    doc = {"label": label, "scans": len(got), "tolerance_m": round(tol, 4), "noise_m": round(bg.noise_m, 4),
           "objects": [object_doc(o) for o in obs]}
    (bgdir / f"{label}.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    say(f"new returns: nearer than the background by {tol * 1000:.0f} mm (max of first_check.fg_tol_m and "
        f"calibration.noise_factor x {bg.noise_m * 1000:.1f} mm, policy); {len(obs)} object(s)")
    for o in obs[:SHOW]:
        s = o.stats
        say(f"  {o.range_m:5.2f} m {o.bearing_deg:+7.1f} deg  diameter {o.diameter_m:.2f} m  seen {s['scans_seen']:3d}/"
            f"{s['scans']}  points/scan median {s['median']:g} min {s['min']} max {s['max']}")
    print(headline(label, obs))
    return 0


def cmd_report(root, robot_id, policy):
    bgdir = newest_background(root, robot_id)
    bg_scans, bg_meta = load_scans(bgdir / "background.npz")
    labels = sorted(p.stem for p in bgdir.glob("*.npz") if p.stem != "background")
    say(f"background {bgdir.relative_to(root)}: {len(bg_scans)} scans")
    for label in labels:
        scans, meta = load_scans(bgdir / f"{label}.npz")
        _, _, obs = analyse(bg_scans, bg_meta, scans, meta, policy)
        print(headline(label, obs))
    if not labels:
        print("FIRST CHECK: no record yet")
    return 0


def reexec_in_car_env(root, robot_id, argv):
    ws = os.environ.get("HIVE_WS", str(Path.home() / "hive_ws"))
    py = str(Path(root) / ".venv" / "bin" / "python")
    cmd = (f"source {root}/scripts/ros_env.sh {robot_id} >&2 || exit 1; set +u; source {ws}/install/setup.bash; "
           f"export {ENV_MARK}={robot_id}; exec {py} {Path(__file__).resolve()} " + " ".join(argv))
    os.execvp("bash", ["bash", "-c", cmd])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(prog="first_check.py", description="HIVE B5 FIRST CHECK (read only).")
    parser.add_argument("robot_id")
    parser.add_argument("command", choices=("background", "record", "report"))
    parser.add_argument("--label")
    parser.add_argument("--root", default=str(ROOT_DEFAULT))
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.command == "record" and not args.label:
        parser.error("record needs --label")
    try:
        profile = fleet.resolve_profile(os.environ, root / ".env")
        policy = load_policy(policy_path(root))
        if args.command == "report":
            return cmd_report(root, args.robot_id, policy)
        lidar_facts(root, args.robot_id, profile)
        if os.environ.get(ENV_MARK) != args.robot_id:
            reexec_in_car_env(root, args.robot_id, argv)
        if args.command == "background":
            return cmd_background(root, args.robot_id, profile, policy)
        return cmd_record(root, args.robot_id, profile, policy, args.label)
    except (Refused, loader.BodyLoadError, fleet.FleetError, PolicyError) as exc:
        print(f"FIRST CHECK: REFUSED {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
