"""The agent's tools, generated from a body's capabilities (B4). Each tool is {name, description, parameters}: an
OpenAI-style function whose parameters are a strict JSON object schema; llm/client.py validates a model's arguments
against it, and safety.py checks every call (from the model or the fallback) before it runs.

    capabilities(body) -> frozenset of camera | depth | lidar | drive | gripper (from the body's sensor and
                          actuator kinds; never a robot id, rule 7)
    build(caps, primitives, limits, mode) -> [tool, ...]

Camera + depth + drive (and the behaviour primitive that turns and drives on visual odometry) give: look, scan,
turn, drive, explore, approach, stop, finish, give_up. mode "goal" (a free-text goal, no object query of its own)
adds an optional `query` to look and scan (safety.py: its words must be the goal's) and `done`, which ends the goal
without a verifier (reported unverified, never succeeded). LiDAR and gripper tools come from this builder in B5 and
B6. Angles: degrees, counter-clockwise positive; headings in the visual odometry frame (0 = where the robot faced
when the goal started), bearings relative to the robot's current heading (positive left).
"""
from __future__ import annotations

CAMERA, DEPTH, LIDAR, DRIVE, GRIPPER = "camera", "depth", "lidar", "drive", "gripper"
FIND, GOAL = "find", "goal"
CAMERA_TOOLS = ("look", "scan", "turn", "drive", "explore", "approach", "stop", "finish", "give_up")
GOAL_TOOLS = CAMERA_TOOLS + ("done",)
MAX_TURN_DEG = 360.0   # one behaviour turns at most one full turn (hive_car_stack.behavior_core.MAX_TURN_DEG)
ID_MAX = 40
REASON_MAX = 300
QUERY_MAX = 80


def capabilities(body) -> frozenset:
    """The capability words of a body: camera, depth, lidar from its sensor kinds; drive from an actuator kind that
    names a drive (differential_drive); gripper from a gripper actuator."""
    summary = body.summary()
    sensors = {s["kind"] for s in summary.get("sensors", [])}
    actuators = {a["kind"] for a in summary.get("actuators", [])}
    caps = {k for k in (CAMERA, DEPTH, LIDAR) if k in sensors}
    if any("drive" in kind for kind in actuators):
        caps.add(DRIVE)
    if GRIPPER in actuators:
        caps.add(GRIPPER)
    return frozenset(caps)


def camera_tools_possible(caps, primitives) -> bool:
    """Camera + depth + drive and the behaviour primitive (closed-loop turn / drive / approach on VO, depth bumper)."""
    return {CAMERA, DEPTH, DRIVE} <= set(caps) and "behavior" in tuple(primitives)


def _obj(props=None, required=()):
    return {"type": "object", "properties": props or {}, "required": list(required), "additionalProperties": False}


def _num(lo, hi, what):
    return {"type": "number", "minimum": lo, "maximum": hi, "description": what}


def _str(max_len, what):
    return {"type": "string", "minLength": 1, "maxLength": max_len, "description": what}


def build(caps, primitives, limits, mode=FIND) -> list:
    """The tool list of a body (module doc). ValueError when the body has no tools for this mode."""
    if mode not in (FIND, GOAL):
        raise ValueError(f"mode must be {FIND!r} or {GOAL!r}, got {mode!r}")
    if not camera_tools_possible(caps, primitives):
        raise ValueError(f"no agent tools: they need camera + depth + drive and the behavior primitive, the body has "
                         f"{sorted(caps)} and primitives {sorted(primitives)}")
    lim = limits
    query = {"query": _str(QUERY_MAX, "the object to detect, in the goal's own words (e.g. 'red box'); omit it to "
                                      "read free space only")} if mode == GOAL else {}
    what = "the goal's object" if mode == FIND else "the query's object"
    tools = [
        ("look", f"Take one fresh look without moving: detect {what} in a new camera frame (each detection: id, "
                 "bearing_deg, range_m from depth, its colour and whether it passes the query's colour check) and read "
                 "free space ahead by bearing sector from depth. With a vision model on the robot it also returns the "
                 "scene: the model's words about the same frame (walls, open floor, objects; a hint, not a "
                 "measurement).", _obj(dict(query))),
        ("scan", f"Turn in place through a full circle in steps of step_deg, looking after each step; stops early, "
                 f"facing it, once {what} passes the check. Returns each heading's clearance and detections, and "
                 f"its scene description when the robot has a vision model.",
         _obj({"step_deg": _num(lim.scan_step_min_deg, lim.scan_step_max_deg, "degrees per step"), **query},
              ["step_deg"])),
        ("turn", f"Turn by deg degrees (counter-clockwise positive), closed loop on visual odometry. It pivots on "
                 f"one wheel, so the front swings forward: it needs {lim.turn_room_m:g} m clear ahead of the front; "
                 f"closer to something, back up first (a negative drive). Turned into a wall (no floor seen, or the "
                 f"odometry lost): turn back by minus the last turn; that turn runs blind.",
         _obj({"deg": _num(-MAX_TURN_DEG, MAX_TURN_DEG, "degrees, counter-clockwise positive")}, ["deg"])),
        ("drive", f"Drive straight m metres, closed loop on visual odometry; a depth bumper stops a forward drive "
                  f"before an obstacle. Negative backs up: along the leg just driven forward, into ground earlier looks "
                  f"saw free, or blind up to "
                  f"{lim.escape_back_m:g} m out of a corner or away from a wall that fills the view (no floor "
                  f"seen), open loop when the odometry is lost there.",
         _obj({"m": _num(-lim.radius_m, lim.radius_m, "metres, forward positive")}, ["m"])),
        ("explore", f"Turn to heading_deg (in the odometry frame: 0 = the heading at the start, counter-clockwise "
                    f"positive), look, then drive up to max_m toward it, less if depth sees an obstacle sooner: it "
                    f"stops {lim.turn_room_m:g} m short of it, so the robot can turn there.",
         _obj({"heading_deg": _num(-180.0, 180.0, "heading in the odometry frame, degrees"),
               "max_m": _num(lim.min_drive_m, lim.explore_max_m, "longest drive, metres")},
              ["heading_deg", "max_m"])),
        ("approach", "Drive up to a detection from the latest look and stop stop_m from it, facing it: the tracker "
                     "follows it, steering on its bearing, slowing by its depth range.",
         _obj({"detection_id": _str(ID_MAX, "a detection id from the latest look or scan"),
               "stop_m": _num(lim.stop_m_min, lim.stop_m_max, "metres between the camera and the object at the "
                                                               "stop")}, ["detection_id", "stop_m"])),
        ("stop", "Stop any motion now.", _obj()),
        ("finish", "Claim the goal is reached, facing the detection named: a verifier checks a fresh frame (the robot "
                   "still, the object passing the query, within stop distance, centred). The only way to succeed.",
         _obj({"detection_id": _str(ID_MAX, "the detection you are facing")}, ["detection_id"])),
        ("give_up", "End the goal without success, saying why.", _obj({"reason": _str(REASON_MAX, "why")},
                                                                       ["reason"])),
    ]
    if mode == GOAL:
        tools.append(("done", "End a goal that names no object to verify (e.g. a motion), with what was done. It is "
                              "reported unverified, never as success.",
                      _obj({"summary": _str(REASON_MAX, "what was done")}, ["summary"])))
    return [{"name": n, "description": d, "parameters": p} for n, d, p in tools]


def names(tools) -> tuple:
    return tuple(t["name"] for t in tools)
