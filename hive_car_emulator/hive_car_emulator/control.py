"""The emulator's control channel (COMMON2 contract 4): for test scripts only, never for agents.

Node `emulator_control` in the control domain. Three std_msgs/String topics carry one JSON object each
(QoS reliable, volatile, keep last 50): requests on /emu/request, replies on /emu/reply, the truth object on
/emu/truth at 20 Hz. handle_request does all the work and touches nothing but the emulator object it is
given; create_node only moves JSON between the topics and handle_message, and publishes truth. A bad
request gets ok: false and an error that says what to fix; it never raises.

The emulator object provides:
    world, faults            the World and the FaultRegistry
    reset_cars()             ROS side of reset: dead bridges back, reply queues emptied, lidar motors on
    fault_started(fault)     ROS side of a new fault (manual_publisher: its node appears)
    faults_ended(faults)     ROS side of ended faults (manual_publisher: its node goes)
    bridges()                {car: {"alive": bool, "commands": int}}
    lidar_motors()           {car: bool} for every car with a lidar

The request's own key `id` is the request id, so the arguments that name an obstacle or a block to remove
are `obstacle_id` and `block_id`. A repeated request id is answered from a reply cache without running the
request again, so a client may resend a request whose reply it missed.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import OrderedDict

from hive_car_emulator.faults import FAULT_NAMES

CONTROL_NODE = "emulator_control"
REQUEST_TOPIC = "/emu/request"
REPLY_TOPIC = "/emu/reply"
TRUTH_TOPIC = "/emu/truth"
QOS_DEPTH = 50
TRUTH_HZ = 20.0
REPLY_CACHE_SIZE = 256

# op -> (required arguments, optional arguments)
OPS = {
    "ping": ((), ()),
    "truth": ((), ()),
    "reset": ((), ()),
    "add_obstacle": (("obstacle",), ()),
    "remove_obstacle": (("obstacle_id",), ()),
    "place_block": (("block",), ()),
    "remove_block": (("block_id",), ()),
    "set_pose": (("car", "x", "y", "yaw"), ()),
    "fault": (("name",), ("car", "duration_s", "outbound", "twist")),
    "clear_faults": ((), ()),
}
# fault name -> (required arguments, optional arguments), besides `name`
FAULT_ARGUMENTS = {
    "scan_stale": (("duration_s",), ("car",)),
    "camera_blackout": (("duration_s",), ("car",)),
    "link_drop": (("car", "duration_s"), ("outbound",)),
    "manual_publisher": (("car",), ("duration_s", "twist")),
    "gripper_stuck": (("duration_s",), ("car",)),
}
# the sensor a car needs for the faults that default to "every car that has one"
FAULT_FEATURE = {"scan_stale": "lidar", "camera_blackout": "camera", "gripper_stuck": "gripper"}
TWIST_KEYS = ("linear_x", "angular_z")
_ID_HINT = " (the request's own 'id' is the request id)"


class Refused(Exception):
    """A request the control channel turns down; the message says what to fix."""


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_arguments(what: str, arguments: dict, required, optional, hint: str = "") -> None:
    for key in required:
        if key not in arguments:
            raise Refused(f"{what} needs argument {key!r}{hint if key.endswith('_id') else ''}")
    allowed = set(required) | set(optional)
    for key in sorted(arguments, key=str):
        if key not in allowed:
            takes = ", ".join(required + optional) or "nothing"
            raise Refused(f"{what} takes no argument {key!r} (takes: {takes})")


def _parse(request) -> tuple:
    """(op, arguments) of a request; Refused for a bad envelope or bad arguments."""
    if not isinstance(request, dict):
        raise Refused(f"a request must be a JSON object {{\"id\": ..., \"op\": ..., ...}}, got {type(request).__name__}")
    rid = request.get("id")
    if not isinstance(rid, str) or not rid:
        raise Refused(f"request 'id' must be a non-empty string, got {rid!r}")
    op = request.get("op")
    if not isinstance(op, str) or op not in OPS:
        raise Refused(f"unknown op {op!r}; known ops: {', '.join(OPS)}")
    arguments = {key: value for key, value in request.items() if key not in ("id", "op")}
    _check_arguments(f"op {op!r}", arguments, *OPS[op], hint=_ID_HINT)
    return op, arguments


def _sim_time(emulator) -> float:
    return emulator.world.truth()["t"]


def truth(emulator) -> dict:
    """The truth object: World.truth() plus wall_time, faults, bridges and lidar_motors (JSON-able)."""
    world_truth = emulator.world.truth()
    return {
        **world_truth,
        "wall_time": time.time(),
        "faults": emulator.faults.snapshot(world_truth["t"]),
        "bridges": emulator.bridges(),
        "lidar_motors": emulator.lidar_motors(),
    }


def _end(emulator, ended) -> None:
    if ended:
        emulator.faults_ended(ended)


def _mapping(arguments: dict, key: str, what: str) -> dict:
    value = arguments[key]
    if not isinstance(value, dict):
        raise Refused(f"{key} must be a mapping ({what}), got {value!r:.80}")
    return value


def _string(arguments: dict, key: str) -> str:
    value = arguments[key]
    if not isinstance(value, str):
        raise Refused(f"{key} must be a string, got {value!r:.80}")
    return value


def _fault_cars(world, name: str, car) -> list:
    """The cars a fault applies to: the named car, or every car with the fault's sensor when none is named."""
    feature = FAULT_FEATURE.get(name)
    if car is None:
        cars = [c for c in world.car_ids if world.has(c, feature)]
        if not cars:
            raise Refused(f"fault {name!r}: no car has a {feature}; nothing to apply it to")
        return cars
    if not isinstance(car, str) or car not in world.car_ids:
        raise Refused(f"fault {name!r}: unknown car {car!r:.80} (known: {', '.join(world.car_ids)})")
    if feature is not None and not world.has(car, feature):
        raise Refused(f"fault {name!r}: car {car!r} has no {feature} (its {feature}.topic is null)")
    return [car]


def _fault_details(name: str, arguments: dict) -> dict:
    """The per-fault extras stored with the fault: link_drop outbound (default false), manual_publisher twist."""
    if name == "link_drop":
        outbound = arguments.get("outbound", False)
        if not isinstance(outbound, bool):
            raise Refused(f"fault 'link_drop': outbound must be true or false, got {outbound!r:.80}")
        return {"outbound": outbound}
    if name == "manual_publisher":
        twist = arguments.get("twist")
        ok = twist is None or (isinstance(twist, dict) and sorted(twist) == sorted(TWIST_KEYS)
                               and all(_is_number(twist[key]) for key in TWIST_KEYS))
        if not ok:
            raise Refused(f"fault 'manual_publisher': twist must be {{\"linear_x\": number, \"angular_z\": number}} "
                          f"with finite numbers, got {twist!r:.80}")
        return {"twist": None if twist is None else {key: float(twist[key]) for key in TWIST_KEYS}}
    return {}


def _fault(emulator, arguments: dict) -> dict:
    name = arguments["name"]
    if not isinstance(name, str) or name not in FAULT_ARGUMENTS:
        raise Refused(f"unknown fault {name!r:.80}; known faults: {', '.join(FAULT_NAMES)}")
    rest = {key: value for key, value in arguments.items() if key != "name"}
    _check_arguments(f"fault {name!r}", rest, *FAULT_ARGUMENTS[name])
    duration = rest.get("duration_s")
    if duration is not None and not (_is_number(duration) and duration > 0):
        raise Refused(f"fault {name!r}: duration_s must be a finite number > 0 of simulated seconds, "
                      f"got {duration!r:.80}")
    details = _fault_details(name, rest)
    cars = _fault_cars(emulator.world, name, rest.get("car"))
    now = _sim_time(emulator)
    until = None
    for car in cars:
        _end(emulator, emulator.faults.clear(name, car))
        fault = emulator.faults.start(name, car, now, duration, **details)
        emulator.fault_started(fault)
        until = fault.until
    return {"until": until, "cars": cars}


def _reset(emulator, _arguments) -> dict:
    _end(emulator, emulator.faults.clear())
    emulator.world.reset()
    emulator.reset_cars()
    return {"t": _sim_time(emulator)}


def _clear_faults(emulator, _arguments) -> dict:
    ended = emulator.faults.clear()
    _end(emulator, ended)
    return {"cleared": len(ended)}


def _set_pose(emulator, arguments) -> dict:
    emulator.world.set_pose(arguments["car"], arguments["x"], arguments["y"], arguments["yaw"])
    return {}


def _mutation(method: str, key: str, check):
    def run(emulator, arguments) -> dict:
        getattr(emulator.world, method)(check(arguments, key))
        return {}

    return run


_HANDLERS = {
    "ping": lambda emulator, _a: {"cars": list(emulator.world.car_ids), "t": _sim_time(emulator), "pid": os.getpid()},
    "truth": lambda emulator, _a: truth(emulator),
    "reset": _reset,
    "add_obstacle": _mutation("add_obstacle", "obstacle", lambda a, k: _mapping(a, k, "an arena obstacle")),
    "remove_obstacle": _mutation("remove_obstacle", "obstacle_id", _string),
    "place_block": _mutation("place_block", "block", lambda a, k: _mapping(a, k, "an arena block")),
    "remove_block": _mutation("remove_block", "block_id", _string),
    "set_pose": _set_pose,
    "fault": _fault,
    "clear_faults": _clear_faults,
}


def _world_refusal(op: str, exc: Exception) -> str:
    text = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
    return text if text.startswith(f"{op} refused") else f"{op} refused: {text}"


def handle_request(emulator, request) -> dict:
    """The reply to one request: {"id", "ok": true, "result"} or {"id", "ok": false, "error"}. Never raises
    for a bad request; World / FaultRegistry refusals (ValueError, KeyError, TypeError) become ok: false."""
    rid = request.get("id") if isinstance(request, dict) else None
    reply_id = rid if isinstance(rid, str) else None
    try:
        op, arguments = _parse(request)
    except Refused as exc:
        return {"id": reply_id, "ok": False, "error": str(exc)}
    try:
        result = _HANDLERS[op](emulator, arguments)
    except Refused as exc:
        return {"id": reply_id, "ok": False, "error": f"{op} refused: {exc}"}
    except (ValueError, KeyError, TypeError) as exc:
        return {"id": reply_id, "ok": False, "error": _world_refusal(op, exc)}
    return {"id": reply_id, "ok": True, "result": result}


class ReplyCache:
    """The replies to the latest request ids, oldest forgotten first (one control thread uses it)."""

    def __init__(self, capacity: int = REPLY_CACHE_SIZE):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity must be a positive integer, got {capacity!r}")
        self._capacity = capacity
        self._replies = OrderedDict()

    def get(self, request_id: str):
        return self._replies.get(request_id)

    def put(self, request_id: str, reply: dict) -> None:
        self._replies[request_id] = reply
        while len(self._replies) > self._capacity:
            self._replies.popitem(last=False)


def handle_message(emulator, text: str, cache: ReplyCache) -> dict:
    """The reply to one /emu/request payload; a request id seen before gets its first reply again."""
    try:
        request = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return {"id": None, "ok": False, "error": f"request is not valid JSON ({exc}); send one JSON object"}
    rid = request.get("id") if isinstance(request, dict) else None
    cached = cache.get(rid) if isinstance(rid, str) and rid else None
    if cached is not None:
        return cached
    reply = handle_request(emulator, request)
    if isinstance(rid, str) and rid:
        cache.put(rid, reply)
    return reply


def control_qos():
    """QoS of the three control topics: reliable, volatile, keep last QOS_DEPTH."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # ROS only when used

    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=QOS_DEPTH, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.VOLATILE)


def create_node(context, emulator):
    """The control node in `context` (the control domain): requests in, replies out, truth at TRUTH_HZ."""
    import rclpy
    from std_msgs.msg import String

    node = rclpy.create_node(CONTROL_NODE, context=context)
    qos = control_qos()
    replies = node.create_publisher(String, REPLY_TOPIC, qos)
    truth_topic = node.create_publisher(String, TRUTH_TOPIC, qos)
    cache = ReplyCache()

    def on_request(message) -> None:
        reply = handle_message(emulator, message.data, cache)
        replies.publish(String(data=json.dumps(reply, allow_nan=False)))

    node.create_subscription(String, REQUEST_TOPIC, on_request, qos)
    node.create_timer(1.0 / TRUTH_HZ, lambda: truth_topic.publish(
        String(data=json.dumps(truth(emulator), allow_nan=False))))
    return node
