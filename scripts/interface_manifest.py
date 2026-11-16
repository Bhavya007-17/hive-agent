#!/usr/bin/env python3
"""Interface manifest: what one robot looks like on the ROS graph, as a JSON document that can be diffed.

    python3 scripts/interface_manifest.py capture <robot_id> [--seconds 6] [--discovery 3] [--out FILE]
                                                             [--ignore-node NAME]... [--root DIR]
    python3 scripts/interface_manifest.py diff <a.json> <b.json>

`capture` joins the robot's ROS domain (scripts/fleet.py, active profile) with its own rclpy Context,
reads the graph, samples every published topic and writes schema hive.interface.v1: nodes, topics (type,
publisher / subscriber nodes with QoS, rate, frame id, a type-specific sample) and services. The caller
sets the RMW; on the laptop: source scripts/ros_local_env.sh.

The document's evidence class follows the fleet file: `emulated` for an emulated robot, else `observed`.
Default output: knowledge/emulated/<robot_id>.json or knowledge/observed/<robot_id>.json. An emulated
capture is refused under knowledge/observed/ and an observed one under knowledge/emulated/: an emulator
result is never filed as a real car. A capture that finds no node is refused, not written.

Left out, so that the document describes the robot and two captures of one graph are identical apart from
captured_at, rates and sample statistics: the capture node itself, hidden names (a path element starting
with '_'), every node's parameter and type-description services, and the nodes named by --ignore-node
(default: the per-robot rosbridge that our own machine runs in the robot's domain; they are listed under
capture.ignored_nodes). /rosout and /parameter_events stay in.

`diff` prints the differences in nodes, topics, types, endpoint nodes, QoS, frame ids, sample geometry and
services. Rates differ only when more than 20 % apart. captured_at, capture, evidence, profile and sample
statistics (inf_fraction, length_of_last) are printed as notes, not differences.

Exit status: capture 0 written, 1 refused or failed; diff 0 same, 1 different; 2 usage error.
"""
import argparse
import datetime
import json
import math
import os
import sys
import time
from pathlib import Path

import fleet

SCHEMA = "hive.interface.v1"
TOOL = "scripts/interface_manifest.py"
EVIDENCE = ("emulated", "observed")
DEFAULT_SECONDS, DEFAULT_DISCOVERY_S = 6.0, 3.0
DEFAULT_IGNORED_NODES = ("/rosbridge_websocket", "/rosapi", "/rosapi_params")
PLUMBING_SERVICES = ("describe_parameters", "get_parameter_types", "get_parameters", "list_parameters",
                     "set_parameters", "set_parameters_atomically", "get_type_description")
UNKNOWN_NODE_MARK = "UNKNOWN"  # an endpoint whose node the RMW could not name yet is kept, not hidden
SCAN_TYPE, IMAGE_TYPE, STRING_TYPE = "sensor_msgs/msg/LaserScan", "sensor_msgs/msg/Image", "std_msgs/msg/String"
RATE_TOLERANCE = 0.20
STATISTIC_KEYS = ("inf_fraction", "length_of_last")
NOTE_KEYS = ("captured_at", "capture", "evidence", "profile")


class ManifestError(Exception):
    """A capture or a document that must be refused."""


# ------------------------------------------------------------------------------------- graph -> car view


def full_name(namespace, name):
    return f"{namespace.rstrip('/')}/{name}"


def _hidden(name):
    return UNKNOWN_NODE_MARK not in name and any(part.startswith("_") for part in name.split("/") if part)


def _plumbing(service):
    return any(service["name"] == f"{service['node']}/{suffix}" for suffix in PLUMBING_SERVICES)


def _endpoint_key(endpoint):
    return endpoint["node"], endpoint["reliability"], endpoint["durability"]


def car_view(graph, own, ignored):
    """The graph without the capture node, hidden names, ignored nodes and per-node plumbing services.

    graph: {"nodes": [full names], "topics": {name: {"types", "publishers", "subscribers"}}, "services":
    [{"name", "type", "node"}]}; an endpoint is {"node", "reliability", "durability"}. Everything in the
    result is sorted and free of duplicates.
    """
    skipped = {own, *ignored}

    def kept(node):
        return node not in skipped and not _hidden(node)

    def endpoints(items):
        unique = {_endpoint_key(e): e for e in items if kept(e["node"])}
        return [unique[key] for key in sorted(unique)]

    topics = {}
    for name in sorted(graph["topics"]):
        info = graph["topics"][name]
        publishers, subscribers = endpoints(info["publishers"]), endpoints(info["subscribers"])
        if not _hidden(name) and (publishers or subscribers):
            topics[name] = {"types": sorted(info["types"]), "publishers": publishers, "subscribers": subscribers}
    services = {(s["name"], s["type"], s["node"]) for s in graph["services"]
                if kept(s["node"]) and not _hidden(s["name"]) and not _plumbing(s)}
    return {
        "nodes": sorted({node for node in graph["nodes"] if kept(node)}),
        "topics": topics,
        "services": [{"name": name, "type": kind, "node": node} for name, kind, node in sorted(services)],
    }


# ------------------------------------------------------------------------------------- message samples


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def summarize(type_name, message):
    """(frame_id or None, type-specific sample) of the last message of a topic."""
    header = getattr(message, "header", None)
    frame_id = getattr(header, "frame_id", None)
    if type_name == SCAN_TYPE:
        beams = len(message.ranges)
        infinite = sum(1 for value in message.ranges if not _finite(value))
        return frame_id, {
            "beams": beams,
            "angle_min": round(float(message.angle_min), 4), "angle_max": round(float(message.angle_max), 4),
            "range_min": round(float(message.range_min), 4), "range_max": round(float(message.range_max), 4),
            "inf_fraction": round(infinite / beams, 2) if beams else None,
        }
    if type_name == IMAGE_TYPE:
        return frame_id, {"width": int(message.width), "height": int(message.height),
                          "encoding": str(message.encoding), "step": int(message.step),
                          "is_bigendian": int(message.is_bigendian)}
    if type_name == STRING_TYPE:
        return frame_id, {"length_of_last": len(message.data)}
    return frame_id, {}


def topic_stat(type_name, count, first_s, last_s, message):
    """rate_hz (None with fewer than 2 messages), frame_id and sample of one sampled topic."""
    rate = round((count - 1) / (last_s - first_s), 1) if count >= 2 and last_s > first_s else None
    frame_id, sample = (None, {}) if message is None else summarize(type_name, message)
    return {"rate_hz": rate, "frame_id": frame_id, "sample": sample}


# ------------------------------------------------------------------------------------- the document


def build_document(meta, view, stats):
    """The hive.interface.v1 document. meta: robot_id, evidence, profile, domain_id, captured_at, seconds,
    rmw, ignored_nodes, notes; view: car_view(); stats: {topic: topic_stat()} for the sampled topics."""
    if meta["evidence"] not in EVIDENCE:
        raise ManifestError(f"evidence must be one of {EVIDENCE}, got {meta['evidence']!r}")
    topics = []
    for name, info in view["topics"].items():
        stat = stats.get(name, {"rate_hz": None, "frame_id": None, "sample": {}})
        topics.append({"name": name, "type": " | ".join(info["types"]), "publishers": info["publishers"],
                       "subscribers": info["subscribers"], "rate_hz": stat["rate_hz"], "frame_id": stat["frame_id"],
                       "sample": stat["sample"]})
    return {
        "schema": SCHEMA,
        "robot_id": meta["robot_id"],
        "evidence": meta["evidence"],
        "profile": meta["profile"],
        "domain_id": meta["domain_id"],
        "captured_at": meta["captured_at"],
        "capture": {"tool": TOOL, "seconds": meta["seconds"], "rmw": meta["rmw"],
                    "ignored_nodes": sorted(meta["ignored_nodes"]), "notes": list(meta["notes"])},
        "nodes": view["nodes"],
        "topics": topics,
        "services": view["services"],
    }


def check_out_path(evidence, path):
    """Refuse a path that files an emulated capture as observed, or an observed one as emulated."""
    other = EVIDENCE[1 - EVIDENCE.index(evidence)]
    parts = Path(path).resolve().parts
    if any(a == "knowledge" and b == other for a, b in zip(parts, parts[1:])):
        raise ManifestError(f"refused: an {evidence} capture must not be written under knowledge/{other}/ "
                            f"({path}); {evidence} results go under knowledge/{evidence}/")


def default_out_path(root, evidence, robot_id):
    return Path(root) / "knowledge" / evidence / f"{robot_id}.json"


# ------------------------------------------------------------------------------------- diff


def _load_document(path):
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    if not isinstance(document, dict) or document.get("schema") != SCHEMA:
        raise ManifestError(f"{path} is not a {SCHEMA} document")
    return document


def _rates_differ(a, b):
    if a is None or b is None:
        return a != b
    return abs(a - b) > RATE_TOLERANCE * max(abs(a), abs(b))


def _set_difference(what, a, b):
    return ([f"{what} only in a: {item}" for item in sorted(set(a) - set(b))]
            + [f"{what} only in b: {item}" for item in sorted(set(b) - set(a))])


def _topic_difference(name, a, b):
    differences, notes = [], []
    for key in ("type", "frame_id"):
        if a[key] != b[key]:
            differences.append(f"topic {name}: {key} differs (a {a[key]!r}, b {b[key]!r})")
    for side in ("publishers", "subscribers"):
        if a[side] != b[side]:
            def shown(endpoints):
                return [f"{e['node']} ({e['reliability']}, {e['durability']})" for e in endpoints]

            differences.append(f"topic {name}: {side} differ (a {shown(a[side])}, b {shown(b[side])})")
    if _rates_differ(a["rate_hz"], b["rate_hz"]):
        differences.append(f"topic {name}: rate_hz differs by more than {RATE_TOLERANCE:.0%} "
                           f"(a {a['rate_hz']}, b {b['rate_hz']})")
    for key in sorted(set(a["sample"]) | set(b["sample"])):
        left, right = a["sample"].get(key), b["sample"].get(key)
        if left != right:
            line = f"topic {name}: sample.{key} differs (a {left!r}, b {right!r})"
            (notes if key in STATISTIC_KEYS else differences).append(line)
    return differences, notes


def diff_documents(a, b):
    """(differences, notes) between two hive.interface.v1 documents."""
    differences = [f"{key} differs (a {a.get(key)!r}, b {b.get(key)!r})" for key in ("robot_id", "domain_id")
                   if a.get(key) != b.get(key)]
    notes = [f"{key} differs (a {a.get(key)!r}, b {b.get(key)!r})" for key in NOTE_KEYS if a.get(key) != b.get(key)]
    differences += _set_difference("node", a["nodes"], b["nodes"])
    topics_a, topics_b = ({topic["name"]: topic for topic in doc["topics"]} for doc in (a, b))
    differences += _set_difference("topic", topics_a, topics_b)
    for name in sorted(set(topics_a) & set(topics_b)):
        topic_differences, topic_notes = _topic_difference(name, topics_a[name], topics_b[name])
        differences, notes = differences + topic_differences, notes + topic_notes

    def services(document):
        return {f"{s['name']} [{s['type']}] of {s['node']}" for s in document["services"]}

    return differences + _set_difference("service", services(a), services(b)), notes


# ------------------------------------------------------------------------------------- capture (needs ROS)


def _endpoint(info):
    return {"node": full_name(info.node_namespace, info.node_name),
            "reliability": info.qos_profile.reliability.name.lower(),
            "durability": info.qos_profile.durability.name.lower()}


def _read_graph(node):
    from rclpy.node import NodeNameNonExistentError

    names = node.get_node_names_and_namespaces()
    topics = {name: {"types": list(types),
                     "publishers": [_endpoint(info) for info in node.get_publishers_info_by_topic(name)],
                     "subscribers": [_endpoint(info) for info in node.get_subscriptions_info_by_topic(name)]}
              for name, types in node.get_topic_names_and_types()}
    services = []
    for name, namespace in names:
        try:
            offered = node.get_service_names_and_types_by_node(name, namespace)
        except NodeNameNonExistentError:
            continue  # the node left the graph between the two readings
        services += [{"name": service, "type": kind, "node": full_name(namespace, name)}
                     for service, kinds in offered for kind in kinds]
    return {"nodes": [full_name(namespace, name) for name, namespace in names], "topics": topics,
            "services": services}


class _Sampler:
    """Counts the messages of one topic and keeps the last one."""

    def __init__(self):
        self.count, self.first_s, self.last_s, self.message = 0, None, None, None

    def __call__(self, message):
        now = time.monotonic()
        self.first_s = now if self.first_s is None else self.first_s
        self.count, self.last_s, self.message = self.count + 1, now, message


def _subscribe(node, name, info, sampler):
    """Subscribe the sampler to one topic; the reason as a note when its type cannot be loaded here."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from rosidl_runtime_py.utilities import get_message

    if len(info["types"]) != 1:
        return f"{name} has {len(info['types'])} types on the graph and was not sampled"
    try:
        message_type = get_message(info["types"][0])
    except (AttributeError, ModuleNotFoundError, ValueError) as exc:
        return f"{name}: type {info['types'][0]} cannot be loaded on this machine and was not sampled ({exc})"
    # Reliable only when every publisher is: such a reader would hear nothing from a best-effort publisher,
    # while a best-effort reader loses large fragmented messages (images) that a reliable publisher sends.
    reliable = all(endpoint["reliability"] == "reliable" for endpoint in info["publishers"])
    qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, durability=DurabilityPolicy.VOLATILE,
                     reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(message_type, name, sampler, qos)
    return None


def capture_domain(domain_id, seconds, discovery_s, ignored):
    """(car view, stats, rmw identifier, notes) of one ROS domain. Needs rclpy."""
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor

    context = Context()
    rclpy.init(context=context, domain_id=domain_id, args=[])
    try:
        node = rclpy.create_node(f"interface_manifest_{os.getpid()}", context=context, enable_rosout=False,
                                 start_parameter_services=False)
        own = full_name(node.get_namespace(), node.get_name())
        time.sleep(discovery_s)
        before = car_view(_read_graph(node), own, ignored)
        samplers, notes = {}, []
        for name, info in before["topics"].items():
            if info["publishers"]:
                sampler = _Sampler()
                note = _subscribe(node, name, info, sampler)
                samplers, notes = ({**samplers, name: sampler}, notes) if note is None else (samplers, notes + [note])
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.1)
        view = car_view(_read_graph(node), own, ignored)
        stats = {name: topic_stat(before["topics"][name]["types"][0], s.count, s.first_s, s.last_s, s.message)
                 for name, s in samplers.items()}
        return view, stats, rclpy.get_rmw_implementation_identifier(), notes
    finally:
        context.try_shutdown()


def _robot(root, environ, robot_id):
    """(profile, robot mapping, ROS environment) of one robot of the active fleet. Raises fleet.FleetError."""
    profile = fleet.resolve_profile(environ, Path(root) / ".env")
    data = fleet.load_fleet(Path(root) / f"fleet.{profile}.yaml")
    env = fleet.robot_env(data, profile, robot_id)
    return profile, next(robot for robot in data["robots"] if robot["id"] == robot_id), env


def capture(args, environ, capture_graph=capture_domain):
    """Capture one robot and write its document; the output path. Raises ManifestError / fleet.FleetError."""
    profile, robot, env = _robot(args.root, environ, args.robot_id)
    evidence = "emulated" if robot["emulated"] else "observed"
    out = default_out_path(args.root, evidence, args.robot_id) if args.out is None else Path(args.out)
    check_out_path(evidence, out)
    for key in ("ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_STATIC_PEERS"):  # `environ` is the process environment
        if key in env:
            environ[key] = env[key]
        else:
            environ.pop(key, None)
    ignored = DEFAULT_IGNORED_NODES if args.ignore_node is None else tuple(args.ignore_node)
    domain_id = int(env["ROS_DOMAIN_ID"])
    view, stats, rmw, notes = capture_graph(domain_id, args.seconds, args.discovery, ignored)
    if not view["nodes"]:
        raise ManifestError(f"refused: no node found in ROS domain {domain_id} for {args.robot_id} ({evidence}) "
                            f"after {args.discovery:g} s of discovery: is the robot"
                            + (" (its emulator)" if evidence == "emulated" else "") + " running?")
    captured_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    document = build_document({"robot_id": args.robot_id, "evidence": evidence, "profile": profile,
                               "domain_id": domain_id, "captured_at": captured_at, "seconds": args.seconds,
                               "rmw": rmw, "ignored_nodes": ignored, "notes": notes}, view, stats)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ManifestError(f"cannot write {out}: {exc}") from exc
    return out, document


# ------------------------------------------------------------------------------------- CLI


def _positive(name, low, high):
    def parse(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{name} must be a number, got {text!r}") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{name} must be {low:g}..{high:g} seconds, got {text}")
        return value

    return parse


def _parser():
    parser = argparse.ArgumentParser(prog="interface_manifest.py",
                                     description="Capture or diff a robot's ROS interface (hive.interface.v1).")
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="capture one robot of the active fleet")
    cap.add_argument("robot_id")
    cap.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help="repo root (fleet files, .env, knowledge/)")
    cap.add_argument("--seconds", type=_positive("--seconds", 1, 120), default=DEFAULT_SECONDS,
                     help="how long topics are sampled")
    cap.add_argument("--discovery", type=_positive("--discovery", 0, 60), default=DEFAULT_DISCOVERY_S,
                     help="seconds of discovery before the graph is read")
    cap.add_argument("--out", help="output file (default: knowledge/<evidence>/<robot_id>.json)")
    cap.add_argument("--ignore-node", action="append", metavar="NAME",
                     help=f"full node name to leave out (default: {', '.join(DEFAULT_IGNORED_NODES)})")
    dif = sub.add_parser("diff", help="compare two documents")
    dif.add_argument("a")
    dif.add_argument("b")
    return parser


def _diff(args):
    try:
        a, b = _load_document(args.a), _load_document(args.b)
    except ManifestError as exc:
        print(f"interface_manifest.py: {exc}", file=sys.stderr)
        return 2
    differences, notes = diff_documents(a, b)
    for note in notes:
        print(f"note  {note}")
    for difference in differences:
        print(f"DIFF  {difference}")
    print("INTERFACE DIFF: SAME" if not differences else f"INTERFACE DIFF: DIFFERENT ({len(differences)} differences)")
    return 0 if not differences else 1


def main(argv=None, environ=None, capture_graph=capture_domain):
    args = _parser().parse_args(argv)
    if args.command == "diff":
        return _diff(args)
    environ = os.environ if environ is None else environ
    try:
        out, document = capture(args, environ, capture_graph)
    except (ManifestError, fleet.FleetError) as exc:
        print(f"interface_manifest.py: {exc}", file=sys.stderr)
        return 1
    print(f"interface_manifest.py: {document['robot_id']} ({document['evidence']}, domain {document['domain_id']}): "
          f"{len(document['nodes'])} nodes, {len(document['topics'])} topics, {len(document['services'])} services "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
