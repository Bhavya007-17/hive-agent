#!/usr/bin/env python3
"""Phase B2 perception node parameters of one camera robot (hive_car_stack/perception_node.py).

Built from the robot's resolved body (scripts/body.py: on the laptop the emulated overlay fills unknowns, on the
desktop never), arena/policy.yaml (perception.*: every number, labelled policy) and, on a
profile that has one, robots/driver/<id>.yaml (the camera driver's runtime parameters, rule 4). The node reads:

    colour      camera.topic (camera.encoding, camera.frame_id, camera.width x camera.height)
    depth       depth.registered_topic + depth.registered_info_topic: the depth registered to the colour image
                (desktop: the RealSense's aligned_depth_to_color; laptop: the emulator's depth, registered by
                construction); the node refuses a depth whose camera_info is not the colour image's frame and size
    width       body.width_m for the corridor; unknown -> no corridor (never a default width)
    vo          B3: the visual odometry beside it (rtabmap_odom rgbd_odometry, node hive_vo): colour, the registered
                depth and its camera_info, frame_id = the colour image's frame (its odometry frame is the optical
                frame of its first image), /hive/vo/odom + /hive/vo/odom_info; vo-args.txt holds its ROS arguments
    detector    the profile's backend: laptop emulated_color (labelled emulated), desktop the backend chosen by
                scripts/detector_bench.py (DECISIONS B2); --backend / --weights override it. The desktop refuses
                emulated_color.
    vlm         the vision model that describes a look's frame for the planner (a hint, never a measurement;
                hive_agent/perception/describe.py): desktop DESKTOP_VLM on the machine's Ollama, laptop none;
                --vlm MODEL overrides it, --vlm none turns it off. Its bounds are policy perception.describe.*

    python3 scripts/perception_params.py [--root DIR] build <robot_id> --out DIR [--backend B] [--weights W] [--vlm M]
    python3 scripts/perception_params.py [--root DIR] check <robot_id> [--backend B] [--weights W] [--vlm M]

Refused (exit 1, nothing written): a robot without a camera and a depth sensor, a fact the node needs unknown on
the profile, a depth encoding other than 16UC1 / 32FC1, the emulated detector off the laptop, a desktop with no
chosen backend. The profile comes from HIVE_FLEET, else from .env. Exit status: 0 ok, 1 refused, 2 usage.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import body
import fleet
from hive_agent.body.strict_yaml import StrictYamlError, load_yaml_strict
from hive_agent.perception.detector import BACKENDS, EMULATED, EMULATED_PROFILES
from hive_agent.policy import PolicyError, load_policy, policy_path

SCHEMA = "hive.perception-params.v1"
DRIVER_SCHEMA = "hive.driver-params.v1"
STATE_TOPIC = "/hive/perception/state"
DETECT_SERVICE = "/hive/perception/detect"
TRACK_SERVICE = "/hive/perception/track"
DESCRIBE_SERVICE = "/hive/perception/describe"
SERVICE_TYPE = "hive_interfaces/srv/FleetControl"   # command + args_json -> ok + result_json (DECISIONS B2)
VO_NODE = "hive_vo"                                  # B3: rtabmap_odom rgbd_odometry on the agent machine
VO_ODOM_TOPIC, VO_INFO_TOPIC = "/hive/vo/odom", "/hive/vo/odom_info"
VO_ODOM_FRAME = "hive_vo_odom"
# B3: the perception node relays the frames it receives to these local topics, and the odometry (and move_mission's
# cross-check) read them there: one copy of the camera crosses the car's Wi-Fi. Measured on the camera car: with the
# odometry as a second reader of colour + aligned depth the stream fell from 15 to 8 fps and the aligned depth stopped
# within 20-40 s; perception alone held 15 fps.
RELAY = {"color": "/hive/vo/in/color", "depth": "/hive/vo/in/depth", "info": "/hive/vo/in/camera_info"}
# rtabmap's own settings we set (strings: rtabmap declares its parameters as strings): reset on the next frame after a
# loss (the behaviour that saw the loss has stopped by then, and a new behaviour starts from the new origin); search a
# feature's match 100 px around its guessed place (default 40): a turn's first and last frames move features ~70 px
# off the constant-velocity guess at the emulator's 5 Hz (B3: "Not enough inliers 6/20" there, then a loss).
VO_RTABMAP = {"Odom/ResetCountdown": "1", "Vis/CorGuessWinSize": "100"}
TRACKER_KIND = "csrt"                                # KCF lost a 3 px/frame box in test_perception (DECISIONS B2)
DEPTH_ENCODINGS = ("16UC1", "32FC1")
# The desktop's detector, chosen by measurement (scripts/detector_bench.py, DECISIONS B2): on 32 real frame pairs
# YOLO-World v2 s had the most strategy-A hits (20, tied with yoloe-11s) at the lowest latency (7.2 ms).
DESKTOP_BACKEND = {"backend": "yolo_world", "weights": "yolov8s-worldv2.pt"}
# The desktop's scene describer, chosen by measurement on saved real frames of the camera car (DECISIONS): a local
# open-source vision-language model served by the machine's Ollama (it runs beside the frames, never through
# rosbridge). The laptop profile has none (VLM_PROFILES).
DESKTOP_VLM = {"model": "qwen3-vl:4b-instruct", "url": "http://127.0.0.1:11434"}
VLM_PROFILES = ("desktop",)
VLM_OFF = "none"
VLM_POLICY = {   # vlm field -> policy key
    "timeout_s": "perception.describe.timeout_s", "warm_timeout_s": "perception.describe.warm_timeout_s",
    "max_tokens": "perception.describe.max_tokens", "num_ctx": "perception.describe.num_ctx",
    "keep_alive_s": "perception.describe.keep_alive_s",
}
NEEDED = ("camera.topic", "camera.type", "camera.frame_id", "camera.width", "camera.height", "camera.encoding",
          "camera.rate_hz", "depth.registered_topic", "depth.registered_info_topic", "depth.encoding")
POLICY = {   # Config field -> policy key
    "inner_frac": "perception.inner_frac",
    "stride_px": "perception.stride_px", "floor_tol_m": "perception.floor.tol_m",
    "floor_iterations": "perception.floor.iterations", "floor_max_tilt_deg": "perception.floor.max_tilt_deg",
    "floor_min_inlier_share": "perception.floor.min_inlier_share", "floor_max_points": "perception.floor.max_points",
    "sanity_rows_frac": "perception.floor.sanity_rows_frac", "sanity_rel_tol": "perception.floor.sanity_rel_tol",
    "sanity_min_row_valid": "perception.floor.sanity_min_row_valid",
    "sector_deg": "perception.freespace.sector_deg", "floor_clear_m": "perception.freespace.floor_clear_m",
    "head_clear_m": "perception.freespace.head_clear_m", "floor_height_tol_m": "perception.floor.height_tol_m",
}
MIN_SCORE = {"yolo_world": "perception.detect.yolo_world_min_score", "yoloe": "perception.detect.yoloe_min_score",
             "grounding_dino": "perception.detect.grounding_dino_box_score"}


class PerceptionParamsError(Exception):
    pass


def driver_file(root, robot_id):
    return Path(root) / "robots" / "driver" / f"{robot_id}.yaml"


def load_driver(root, robot_id, profile):
    """{node, steps, evidence} of robots/driver/<id>.yaml for this profile, None without one. Raises on a bad file."""
    path = driver_file(root, robot_id)
    if not path.exists():
        return None
    try:
        data = load_yaml_strict(path)
    except StrictYamlError as exc:
        raise PerceptionParamsError(f"{path}: {exc}") from exc
    keys = {"schema", "robot_id", "profile", "node", "steps", "settle_s", "evidence"}
    problems = [f"unknown or missing keys {sorted(set(data) ^ keys)}"] if set(data) != keys else []
    if data.get("schema") != DRIVER_SCHEMA:
        problems.append(f"schema must be {DRIVER_SCHEMA}")
    if data.get("robot_id") != robot_id:
        problems.append(f"robot_id must be {robot_id}")
    if data.get("profile") not in fleet.PROFILES:
        problems.append(f"profile must be one of {fleet.PROFILES}")
    node = data.get("node")
    if not (isinstance(node, str) and node.startswith("/") and len(node) > 1):
        problems.append("node must be an absolute node name")
    steps = data.get("steps")
    if not (isinstance(steps, list) and steps and all(
            isinstance(s, list) and len(s) == 2 and isinstance(s[0], str) and s[0]
            and isinstance(s[1], (str, bool, int, float)) for s in steps)):
        problems.append("steps must be a non-empty list of [parameter name, string | bool | number]")
    settle = data.get("settle_s")
    if not (isinstance(settle, (int, float)) and not isinstance(settle, bool) and 0 < settle <= 60):
        problems.append("settle_s must be the seconds between steps (0 < s <= 60)")
    if not (isinstance(data.get("evidence"), str) and data["evidence"].strip()):
        problems.append("evidence must name where the values come from")
    if problems:
        raise PerceptionParamsError(f"{path}: {'; '.join(problems)}")
    if data["profile"] != profile:
        return None
    return {"node": node, "steps": steps, "settle_s": float(settle), "evidence": data["evidence"],
            "file": str(path.relative_to(root))}


def _backend(profile, backend, weights, policy):
    if backend is None:
        if profile in EMULATED_PROFILES:
            backend = EMULATED
        elif DESKTOP_BACKEND is None:
            raise PerceptionParamsError("no detector chosen for the desktop yet: run scripts/detector_bench.py "
                                        "(Phase B2 step 5) or pass --backend and --weights")
        else:
            backend, weights = DESKTOP_BACKEND["backend"], weights or DESKTOP_BACKEND["weights"]
    if backend not in BACKENDS:
        raise PerceptionParamsError(f"unknown detector backend {backend!r} (one of {', '.join(BACKENDS)})")
    if backend == EMULATED:
        if profile not in EMULATED_PROFILES:
            raise PerceptionParamsError(f"the {EMULATED} detector runs only on the laptop profile, not on {profile}")
        keys = ["perception.detect.emulated_min_area_px", "perception.detect.emulated_s_min"]
        return {"name": backend, "emulated": True, "weights": None, "min_area_px": int(policy.value(keys[0])),
                "s_min": int(policy.value(keys[1])), "policy": keys}
    if not weights:
        raise PerceptionParamsError(f"backend {backend} needs --weights")
    keys = [MIN_SCORE[backend]] + (["perception.detect.grounding_dino_text_score"] if backend == "grounding_dino"
                                   else [])
    out = {"name": backend, "emulated": False, "weights": weights, "min_score": policy.value(keys[0]),
           "policy": keys}
    if backend == "grounding_dino":
        out["text_score"] = policy.value(keys[1])
    return out


def _vlm(profile, vlm, policy):
    """The vlm block: {backend, model, url, <VLM_POLICY fields>, policy} or None (none on this profile, or vlm
    "none"). vlm None takes the profile's default."""
    if vlm is None:
        if profile not in VLM_PROFILES:
            return None
        vlm = DESKTOP_VLM["model"]
    if not isinstance(vlm, str) or not vlm.strip() or any(c.isspace() for c in vlm.strip()):
        raise PerceptionParamsError(f"--vlm must be an Ollama model id or {VLM_OFF!r}, got {vlm!r}")
    if vlm.strip() == VLM_OFF:
        return None
    try:
        bounds = {field: policy.value(key) for field, key in VLM_POLICY.items()}
    except KeyError as exc:
        raise PerceptionParamsError(f"the vision model's bounds: {exc.args[0]}") from exc
    return {"backend": "ollama", "model": vlm.strip(), "url": DESKTOP_VLM["url"], **bounds,
            "policy": list(VLM_POLICY.values())}


def build(root, robot_id, profile, backend=None, weights=None, with_detector=True, vlm=None):
    """hive.perception-params.v1 of one robot. Raises PerceptionParamsError. with_detector False (capture and bench
    tools): no detector block ("backend": None), so the desktop builds before its detector is chosen. vlm: an
    Ollama model id, "none", or None for the profile's (module doc)."""
    root = Path(root)
    try:
        loaded = body.load(root / "robots", robot_id, profile)
        policy = load_policy(policy_path(root))
    except (body.BodyError, PolicyError, ValueError) as exc:
        raise PerceptionParamsError(str(exc)) from exc
    facts = body.resolved_facts(loaded)
    kinds = {sensor.kind for sensor in loaded.model.sensors}
    if not {"camera", "depth"} <= kinds:
        raise PerceptionParamsError(f"{robot_id}: perception needs a camera and a depth sensor; its sensors are "
                                    f"{sorted(kinds) or 'none'}")
    unknown = [k for k in NEEDED if facts[k]["value"] is None]
    if unknown:
        raise PerceptionParamsError(f"{robot_id}: unknown on profile {profile}: {', '.join(unknown)} (never a "
                                    f"default; B1 observes them on the desktop, the emulated overlay on the laptop)")
    value = lambda key: facts[key]["value"]  # noqa: E731
    if value("depth.encoding") not in DEPTH_ENCODINGS:
        raise PerceptionParamsError(f"{robot_id}: depth.encoding {value('depth.encoding')!r} is not one of "
                                    f"{DEPTH_ENCODINGS}")
    if value("camera.encoding") not in ("rgb8", "bgr8"):
        raise PerceptionParamsError(f"{robot_id}: camera.encoding {value('camera.encoding')!r} is not rgb8 or bgr8")
    width = facts.get("body.width_m", {"value": None, "evidence": "unknown"})
    used = list(NEEDED) + ["body.width_m", "camera.mount_z_m"]
    config = {field: policy.value(key) for field, key in POLICY.items()}
    config["width_m"] = width["value"]
    # the floor fit's camera height (B3): the body's camera.mount_z_m when known (self-measured on the desktop)
    config["floor_expected_height_m"] = (facts.get("camera.mount_z_m") or {}).get("value")
    vlm_block = _vlm(profile, vlm, policy)
    return {
        "schema": SCHEMA, "robot_id": robot_id, "profile": profile,
        "topics": {"color": value("camera.topic"), "depth": value("depth.registered_topic"),
                   "info": value("depth.registered_info_topic"), "state": STATE_TOPIC},
        "services": {"detect": DETECT_SERVICE, "track": TRACK_SERVICE, "describe": DESCRIBE_SERVICE,
                     "type": SERVICE_TYPE},
        "image": {"frame_id": value("camera.frame_id"), "width": value("camera.width"),
                  "height": value("camera.height"), "encoding": value("camera.encoding"),
                  "rate_hz": value("camera.rate_hz"), "depth_encoding": value("depth.encoding")},
        "backend": _backend(profile, backend, weights, policy) if with_detector else None,
        "vlm": vlm_block,
        "tracker": {"kind": TRACKER_KIND, "reseed_s": policy.value("perception.track.reseed_s"),
                    "min_iou": policy.value("perception.track.min_iou")},
        "state_hz": policy.value("perception.state_hz"),
        "config": config,
        "driver": load_driver(root, robot_id, profile),
        "runs_dir": str(root / "runs" / "perception" / robot_id),
        "facts": {k: {"value": facts[k]["value"], "evidence": facts[k]["evidence"]} for k in used if k in facts},
        "policy": {key: policy.value(key) for key in list(POLICY.values()) + ["perception.state_hz",
                                                                               "perception.track.reseed_s",
                                                                               "perception.track.min_iou",
                                                                               "behavior.vo_stale_periods"]
                   + (list(VLM_POLICY.values()) if vlm_block else [])},
        "vo": {"node": VO_NODE, "frame_id": value("camera.frame_id"), "odom_frame_id": VO_ODOM_FRAME,
               "rgb": RELAY["color"], "depth": RELAY["depth"], "info": RELAY["info"], "relay": dict(RELAY),
               "odom": VO_ODOM_TOPIC, "odom_info": VO_INFO_TOPIC,
               "approx_sync_max_interval_s": round(1.0 / value("camera.rate_hz"), 4),
               "stale_s": round(policy.value("behavior.vo_stale_periods") / value("camera.rate_hz"), 4),
               "rtabmap": dict(VO_RTABMAP)},
    }


def vo_args(doc):
    """The ROS arguments of rgbd_odometry for one params document (one per line in vo-args.txt)."""
    vo = doc["vo"]
    out = ["-r", f"__node:={vo['node']}", "-p", f"frame_id:={vo['frame_id']}", "-p",
           f"odom_frame_id:={vo['odom_frame_id']}", "-p", "publish_tf:=false", "-p", "approx_sync:=true", "-p",
           f"approx_sync_max_interval:={vo['approx_sync_max_interval_s']}", "-p", "wait_for_transform:=0.2",
           "-p", "qos_image:=2", "-p", "qos_camera_info:=2"]
    for key, val in vo["rtabmap"].items():
        out += ["-p", f"{key}:='{val}'"]
    for name, topic in (("rgb/image", vo["rgb"]), ("depth/image", vo["depth"]), ("rgb/camera_info", vo["info"]),
                        ("odom", vo["odom"]), ("odom_info", vo["odom_info"])):
        out += ["-r", f"{name}:={topic}"]
    return out


def _parser():
    parser = argparse.ArgumentParser(prog="perception_params.py", description="HIVE Phase B2 perception params.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write perception-params.json")
    b.add_argument("robot_id")
    b.add_argument("--out", required=True)
    c = sub.add_parser("check", help="print hive.perception-params.v1, write nothing")
    c.add_argument("robot_id")
    for p in (b, c):
        p.add_argument("--backend")
        p.add_argument("--weights")
        p.add_argument("--vlm", help=f"the Ollama vision model id that describes a look's frame, or {VLM_OFF!r}")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = fleet.resolve_profile(environ, root / ".env")
        doc = build(root, args.robot_id, profile, args.backend, args.weights, vlm=args.vlm)
    except (fleet.FleetError, PerceptionParamsError) as exc:
        print(f"perception_params.py: REFUSED: {exc}", file=sys.stderr)
        return 1
    if args.command == "check":
        print(json.dumps(doc, indent=2))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "perception-params.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    (out / "vo-args.txt").write_text("\n".join(vo_args(doc)) + "\n", encoding="utf-8")
    b = doc["backend"]
    print(f"perception_params.py: {args.robot_id} ({profile}): wrote {out / 'perception-params.json'}; detector "
          f"{b['name']}{' (EMULATED)' if b['emulated'] else ''}{' ' + b['weights'] if b['weights'] else ''}; "
          f"vision model {doc['vlm']['model'] if doc['vlm'] else 'none'}; "
          f"driver steps {len(doc['driver']['steps']) if doc['driver'] else 0}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
