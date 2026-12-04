#!/usr/bin/env python3
"""Phase B2 step 5: capture colour + registered depth pairs of one camera robot while a person rearranges the scene.

    perception_capture.py <robot_id> --out DIR [--n 32] [--max-s 900] [--no-driver]

Run in the car's domain (`source scripts/ros_env.sh <id>`, the workspace overlay, PYTHONPATH with hive_car_stack and
hive_agent; scripts/perception_capture.sh does it). Nothing moves: the robot only looks. It first sets the camera
driver's runtime parameters (robots/driver/<id>.yaml, as the perception node; --no-driver when the node is up and
already set them), then takes a frame pair each time the scene has CHANGED since the last capture and has then
held STILL: the person moves the objects, steps out of view, and the pair is taken. Nobody says where anything is.

    changed  more than CHANGE_FRAC of the pixels of a 4x downscaled grey frame differ by more than DIFF_LEVEL grey
             levels from the last captured frame (the first pair is taken once the scene is still)
    still    every frame of the last STILL_S seconds differs from the one before it in less than STILL_FRAC of pixels

These are the capture tool's own thresholds (when to press the shutter), not perception numbers. Files: NNN.color.png
(BGR), NNN.depth.png (uint16 millimetres, registered to the colour image), NNN.json (stamps, pair skew, frame age,
intrinsics), capture.json (the run). Exit 0 when n pairs were taken, 1 otherwise.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import fleet
import perception_params

DIFF_LEVEL = 25
CHANGE_FRAC = 0.02
STILL_FRAC = 0.004
STILL_S = 1.5


def grey_small(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, (g.shape[1] // 4, g.shape[0] // 4), interpolation=cv2.INTER_AREA)


def frac_changed(a, b):
    return float(np.count_nonzero(cv2.absdiff(a, b) > DIFF_LEVEL)) / a.size


def main(argv=None):
    p = argparse.ArgumentParser(prog="perception_capture.py")
    p.add_argument("robot_id")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--max-s", type=float, default=900.0)
    p.add_argument("--no-driver", action="store_true")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parent.parent
    profile = fleet.resolve_profile(os.environ, root / ".env")
    params = perception_params.build(root, args.robot_id, profile, with_detector=False)
    params["runs_dir"] = args.out
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import CameraInfo, Image
    from hive_agent.perception.core import PerceptionCore, decode_image
    from hive_car_stack.perception_node import SENSOR_QOS, apply_driver, stamp_of

    rclpy.init(args=[])
    node = rclpy.create_node(f"perception_capture_{os.getpid()}", enable_rosout=False)
    say = lambda text: print(f"[capture] {text}", flush=True)  # noqa: E731
    if params["driver"] and not args.no_driver:
        if not apply_driver(node, params["driver"], say):
            say("driver parameters not applied: nothing captured")
            return 1
    core = PerceptionCore(params, None)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    t = params["topics"]
    node.create_subscription(Image, t["color"], lambda m: core.on_color(
        stamp_of(m.header), decode_image(m.data, m.encoding, m.width, m.height, m.step, bool(m.is_bigendian))),
        SENSOR_QOS)
    node.create_subscription(Image, t["depth"], lambda m: core.on_depth(
        stamp_of(m.header), decode_image(m.data, m.encoding, m.width, m.height, m.step, bool(m.is_bigendian))),
        SENSOR_QOS)
    node.create_subscription(CameraInfo, t["info"], lambda m: core.on_info(m.width, m.height, list(m.k),
                                                                           m.header.frame_id), SENSOR_QOS)
    say(f"{args.robot_id} ({profile}): colour {t['color']}, depth {t['depth']}; taking {args.n} pairs, one each time "
        f"the scene changed and then held still {STILL_S:g} s (max {args.max_s:g} s)")
    start = time.monotonic()
    last_seen, last_captured, still_since, taken, records = None, None, None, 0, []
    last_stamp = None
    while taken < args.n and time.monotonic() - start < args.max_s:
        ex.spin_once(timeout_sec=0.05)
        pair, info = core.newest_pair()
        if pair is None or pair[0] == last_stamp:
            continue
        error = core.registration_error()
        if error:
            say(f"waiting: {error}")
            time.sleep(1.0)
            continue
        stamp, rgb, depth_m, skew = pair
        last_stamp = stamp
        small = grey_small(rgb)
        now = time.monotonic()
        if last_seen is None or frac_changed(small, last_seen) >= STILL_FRAC:
            still_since = now
        last_seen = small
        changed = last_captured is None or frac_changed(small, last_captured) > CHANGE_FRAC
        if not (changed and now - still_since >= STILL_S):
            continue
        name = f"{taken:03d}"
        cv2.imwrite(str(out / f"{name}.color.png"), np.ascontiguousarray(rgb[..., ::-1]))
        cv2.imwrite(str(out / f"{name}.depth.png"), np.clip(np.rint(depth_m * 1000), 0, 65535).astype(np.uint16))
        rec = {"frame": name, "stamp": stamp, "pair_skew_s": round(skew, 4), "frame_age_s": round(time.time() - stamp, 3),
               "changed_frac": None if last_captured is None else round(frac_changed(small, last_captured), 4),
               "intrinsics": {"width": info.width, "height": info.height, "fx": info.fx, "fy": info.fy,
                              "cx": info.cx, "cy": info.cy, "frame_id": info.frame_id},
               "depth_valid_share": round(float(np.count_nonzero(depth_m > 0)) / depth_m.size, 4)}
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
        records.append(rec)
        last_captured = small
        taken += 1
        say(f"pair {taken}/{args.n} taken (changed {rec['changed_frac']}, skew {rec['pair_skew_s']} s); "
            f"rearrange the objects for the next one")
    (out / "capture.json").write_text(json.dumps({"robot_id": args.robot_id, "profile": profile, "n": taken,
                                                   "topics": t, "elapsed_s": round(time.monotonic() - start, 1),
                                                   "change_frac": CHANGE_FRAC, "still_frac": STILL_FRAC,
                                                   "still_s": STILL_S, "frames": records}, indent=1) + "\n")
    say(f"{taken} pairs in {out}")
    node.destroy_node()
    rclpy.shutdown()
    return 0 if taken >= args.n else 1


if __name__ == "__main__":
    sys.exit(main())
