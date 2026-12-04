#!/usr/bin/env python3
"""Phase B2 laptop gate, emulator part: the perception node finds the red block with the emulated_color detector and
its range matches the depth buffer. Test harness only: it reads emulator truth (scripts/emu_ctl.py truth); the node
never does.

    b2_checks.py run --robot <id> --out DIR     (in the robot's domain: source scripts/ros_env.sh <id> first;
                                                      the emulators and scripts/perception_up.sh <id> are up)

Items (each judge is first shown refusing a bad copy of the evidence, then run on the real one):
  a  detect "red block": exactly one detection passes, its colour is red, every result says emulated / emulated_color
  b  its range_m is the depth buffer's: recomputed from the depth image the node saved with the answer (median of the
     inner 50 % of the box, the optical-frame point at the box centre) within 2 mm
  c  its range_m matches emulator truth: the camera (car pose + camera mount) to the block's near face, within 5 cm
  d  the colour check refuses: "blue block" passes nothing and lists the red block as rejected for its colour
  e  state: the floor fit gives the camera mount height (5 mm) and pitch (1 deg), the depth sanity check passes
  f  track: started on the red detection, the state follows it (tracking, range within 5 % of the detection's)
Prints one line per item and B2 EMULATOR: PASS | FAIL. Exit 0 pass, 1 fail.
"""
import argparse
import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import body
import perception_call
from hive_agent.perception.color import inner_box

ROOT = Path(__file__).resolve().parent.parent
BLOCK_LABEL = "red_block"


def judge_a(det_result):
    passed = det_result["detections"]
    if not det_result.get("emulated") or det_result.get("backend") != "emulated_color":
        return False, f"not labelled emulated: emulated={det_result.get('emulated')} backend={det_result.get('backend')}"
    if len(passed) != 1 or passed[0]["colour"]["name"] != "red":
        return False, f"{len(passed)} detections passed: {[d['colour'] for d in passed]}"
    return True, f"1 red detection {passed[0]['id']} score {passed[0]['score']} bbox {passed[0]['bbox']}"


def range_from_depth_png(det, depth_png, k):
    depth_m = cv2.imread(str(depth_png), cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000.0
    x0, y0, x1, y1 = inner_box(det["bbox"], 0.5, depth_m.shape[1], depth_m.shape[0])
    region = depth_m[y0:y1, x0:x1]
    z = float(np.median(region[region > 0]))
    u, v = (det["bbox"][0] + det["bbox"][2]) / 2, (det["bbox"][1] + det["bbox"][3]) / 2
    xyz = ((u - k["cx"]) * z / k["f"], (v - k["cy"]) * z / k["f"], z)
    return math.sqrt(sum(c * c for c in xyz))


def judge_b(det, depth_png, k):
    expected = range_from_depth_png(det, depth_png, k)
    err = abs(det["range_m"] - expected)
    return err <= 0.002, f"range_m {det['range_m']} vs depth buffer {expected:.4f} (|err| {err * 1000:.1f} mm)"


def truth_range(truth, facts, robot):
    car = truth["cars"][robot]
    block = next(b for b in truth["blocks"].values() if b["label"] == BLOCK_LABEL)
    mx, mz = facts["camera.mount_x_m"]["value"], facts["camera.mount_z_m"]["value"]
    cam = (car["x"] + mx * math.cos(car["yaw"]), car["y"] + mx * math.sin(car["yaw"]), mz)
    half = facts["block.size_m"] / 2
    dx, dy = block["x"] - cam[0], block["y"] - cam[1]
    dist = math.hypot(dx, dy)
    near = (dist - half, 0.0)   # the near face's centre line, along the line of sight (block yaw 0 or not)
    return math.sqrt(near[0] ** 2 + (half - cam[2]) ** 2), {"camera": cam, "block": (block["x"], block["y"])}


def judge_c(det, expected):
    err = abs(det["range_m"] - expected)
    return err <= 0.05, f"range_m {det['range_m']} vs truth {expected:.3f} (|err| {err:.3f} m)"


def judge_d(blue_result):
    if blue_result["detections"]:
        return False, f"{len(blue_result['detections'])} detections passed a query for a colour nobody has"
    red = [d for d in blue_result["rejected"] if d["colour"]["name"] == "red"]
    if not red or "not blue" not in red[0].get("rejected", ""):
        return False, f"the red block is not rejected for its colour: {blue_result['rejected']}"
    return True, f"0 passed, red block rejected: {red[0]['rejected']}"


def judge_e(state, facts):
    floor = state.get("floor") or {}
    if not floor.get("ok"):
        return False, f"no floor: {floor}"
    dh = abs(floor["camera_height_m"] - facts["camera.mount_z_m"]["value"])
    dt = abs(floor["tilt_deg"] - facts["camera.pitch_down_deg"]["value"])
    ok = dh <= 0.005 and dt <= 1.0 and (state.get("sanity") or {}).get("ok") and state.get("fps", 0) > 0
    return bool(ok), (f"floor height {floor['camera_height_m']} (mount {facts['camera.mount_z_m']['value']}), tilt "
                      f"{floor['tilt_deg']} (pitch {facts['camera.pitch_down_deg']['value']}), sanity "
                      f"{state.get('sanity')}, fps {state.get('fps')}")


def judge_f(track, det):
    if not track or track.get("state") != "tracking" or track.get("range_m") is None:
        return False, f"track {track}"
    err = abs(track["range_m"] - det["range_m"]) / det["range_m"]
    return err <= 0.05, f"tracking {track['id']} updates {track['updates']} range {track['range_m']} ({err:.1%} off)"


def verdict(item, bad, good):
    """bad: (ok, why) on a broken copy (must be False); good: (ok, why) on the evidence."""
    lines = [f"  {item} bad copy: {'REFUSED' if not bad[0] else 'ACCEPTED (judge broken)'}: {bad[1]}"]
    ok = (not bad[0]) and good[0]
    lines.append(f"ITEM {item}: {'PASS' if ok else 'FAIL'}: {good[1]}")
    return ok, lines


def main(argv=None):
    p = argparse.ArgumentParser(prog="b2_checks.py")
    p.add_argument("command", choices=("run",))
    p.add_argument("--robot", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    facts = body.resolve(ROOT / "robots", args.robot, "laptop")
    truth = json.loads(subprocess.run([sys.executable, str(ROOT / "scripts" / "emu_ctl.py"), "truth"], check=True,
                                      capture_output=True, text=True).stdout)
    arena = yaml.safe_load((ROOT / "arena" / "arena.laptop.yaml").read_text())   # emulator world: judges only
    block = next(b for b in arena["blocks"] if b["label"] == BLOCK_LABEL)
    facts["block.size_m"] = block["size_m"]
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    c = perception_call.Client()
    try:
        c.spin(2.0)
        _, red, _ = c.call(perception_call.DETECT, "detect", {"query": "red block"})
        _, blue, _ = c.call(perception_call.DETECT, "detect", {"query": "blue block"})
        state = next((s for _, s in reversed(c.states) if not s.get("error")), {})
        det = red["detections"][0] if red.get("detections") else None
        track = None
        if det is not None:
            ok, started, _ = c.call(perception_call.TRACK, "start", {"id": det["id"]})
            c.states.clear()
            c.spin(3.0)
            track = next((s["track"] for _, s in reversed(c.states) if s.get("track")), None)
            c.call(perception_call.TRACK, "stop", {})
    finally:
        c.node.destroy_node()
        perception_call.rclpy.shutdown()
    for name, doc in (("detect_red.json", red), ("detect_blue.json", blue), ("state.json", state),
                      ("track.json", track)):
        (out / name).write_text(json.dumps(doc, indent=1))
    print(f"detect red block: {json.dumps(red)[:400]}")
    all_ok, lines = True, []

    def run(item, bad, good):
        nonlocal all_ok
        ok, got = verdict(item, bad, good)
        all_ok &= ok
        lines.extend(got)

    bad = copy.deepcopy(red)
    bad["emulated"] = False
    run("a", judge_a(bad), judge_a(red))
    if det is None:
        lines.append("ITEM b-f: FAIL: no red detection")
        all_ok = False
    else:
        f = facts["camera.width"]["value"] / 2 / math.tan(math.radians(facts["camera.hfov_deg"]["value"]) / 2)
        k = {"f": f, "cx": (facts["camera.width"]["value"] - 1) / 2, "cy": (facts["camera.height"]["value"] - 1) / 2}
        depth_png = Path(red["image"][:-4] + ".depth.png")
        run("b", judge_b({**det, "range_m": det["range_m"] * 1.05}, depth_png, k), judge_b(det, depth_png, k))
        expected, where = truth_range(truth, facts, args.robot)
        lines.append(f"  c truth: camera {tuple(round(v, 3) for v in where['camera'])}, block {where['block']}")
        run("c", judge_c({**det, "range_m": det["range_m"] + 0.2}, expected), judge_c(det, expected))
        bad_blue = copy.deepcopy(blue)
        bad_blue["detections"] = [dict(det)]
        run("d", judge_d(bad_blue), judge_d(blue))
        bad_state = copy.deepcopy(state)
        if bad_state.get("floor"):
            bad_state["floor"]["camera_height_m"] += 0.05
        run("e", judge_e(bad_state, facts), judge_e(state, facts))
        run("f", judge_f({**(track or {}), "state": "lost"}, det), judge_f(track, det))
    print("\n".join(lines))
    print(f"B2 EMULATOR: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
