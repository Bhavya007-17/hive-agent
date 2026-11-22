#!/usr/bin/env python3
"""FAKE AgenticROS MCP server for the tests of hive_agent.act.agenticros: never a car, never Synapse.

A stdio MCP server built with the mcp SDK's lowlevel server. Its tools answer in the shapes of the real handlers in
$SYNAPSE/packages/synapse-claude-code/src/tools.ts (Synapse pinned at 6f7b7840), cited per handler; the types and
`required` of every inputSchema are copied from there. Every text it returns says FAKE, and so does its name.

Its behaviour comes from the JSON scenario file named by FAKE_AGENTICROS_SCENARIO (every key optional):

    record        JSONL file: every tools/call is appended as {"tool", "arguments"} before anything else happens
    record_env    JSON file written at start: {"env": the environment execve delivered, "home_entries": the entries
                  of its HOME directory, or null}
    hide_tools    tool names left out of tools/list
    robots        the ros2_list_robots robots (default: [default_robot()])
    capabilities  the ros2_list_capabilities capabilities, verbatim (default: DEFAULT_CAPABILITIES)
    topics        the ros2_list_topics topics, [{"name", "type"}]
    hang          tool names that never answer
    is_error      {tool: message}: answer isError "Tool error: <message>", as index.ts:101-107 wraps a throw
    exit_on       {tool: "exit" | "kill"}: the process ends while that call is in flight
    published_as  the topic ros2_publish reports instead of the one it was given
    reads         {topic: message}: ros2_subscribe_once answers it; any other topic times out (tools.ts:1417-1420)
    snapshot      {"topic", "width", "height", "mime_type", "image_b64"}; "image_b64": null -> no image item
    estop         {"topic": t} or {"skipped": "no_mobile_base"} (default: the robot's cmd_vel binding)
    mission       {"status": "ok" | "error" | "cancelled", "delay_s": seconds before the answer}
    run_mission_id
                  "honour" (default: HIVE agent patch v2, the caller's mission_id names the mission, refused when
                  malformed or running), "ignore" (advertised, but the mission runs under a generated id) or "absent"
                  (an unpatched server: no mission_id in run_mission's inputSchema, a given one is ignored)
    service       {"success": bool, "response": {...}}
    cancel        {"found": bool, "already_cancelled": bool} for a mission that is not running (a running one is
                  found and ends cancelled, with the cancel's reason)
"""
import json
import os
import re
import signal
import sys
import uuid

import anyio
import jsonschema
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

FAKE = "FAKE AgenticROS server (tests only)"
SCENARIO_ENV = "FAKE_AGENTICROS_SCENARIO"
DEFAULT_ROBOT_ID = "robot_a"
GUARD_DIRECT_TOPIC = "/hive/cmd_vel_in"
TRUNCATED = "[truncated: message too large]"
MAX_TOPICS = 50  # tools.ts:1291
MAX_READ_CHARS = 8000  # tools.ts:1423

_ROBOT_ID = {"type": "string"}
# Types and `required` of tools.ts TOOLS (:140-678); descriptions left out.
TOOL_SCHEMAS = {
    "ros2_list_topics": {"type": "object", "properties": {}},  # :141-146
    "ros2_list_capabilities": {  # :147-158
        "type": "object",
        "properties": {"robot_id": _ROBOT_ID, "capability": {"type": "string"}},
    },
    "ros2_list_robots": {"type": "object", "properties": {}},  # :187-192
    "ros2_publish": {  # :224-238
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "type": {"type": "string"},
            "message": {"type": "object"},
            "robot_id": _ROBOT_ID,
        },
        "required": ["topic", "type", "message"],
    },
    "ros2_subscribe_once": {  # :239-253
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "type": {"type": "string"},
            "timeout": {"type": "number"},
            "robot_id": _ROBOT_ID,
        },
        "required": ["topic"],
    },
    "ros2_service_call": {  # :254-268
        "type": "object",
        "properties": {
            "service": {"type": "string"},
            "type": {"type": "string"},
            "args": {"type": "object"},
            "robot_id": _ROBOT_ID,
        },
        "required": ["service"],
    },
    "ros2_camera_snapshot": {  # :311-324
        "type": "object",
        "properties": {
            "topic": {"type": "string"},
            "message_type": {"type": "string"},
            "timeout": {"type": "number"},
            "robot_id": _ROBOT_ID,
        },
    },
    "ros2_estop": {"type": "object", "properties": {"robot_id": _ROBOT_ID}},  # :357-367
    "run_mission": {  # :601-624, with HIVE agent patch v2's mission_id
        "type": "object",
        "properties": {"goal": {"type": "string"}, "mission": {"type": "object"}, "robot_id": _ROBOT_ID,
                       "mission_id": {"type": "string"}},
    },
    "mission_cancel": {  # :625-643
        "type": "object",
        "properties": {"mission_id": {"type": "string"}, "reason": {"type": "string"}},
        "required": ["mission_id"],
    },
}


class _UnknownRobot(Exception):
    """A robot_id the scenario does not know (core/src/robots.ts:199-204)."""


# ------------------------------------------------------------------ scenario values the tests build on


def default_robot(robot_id=DEFAULT_ROBOT_ID, cmd_vel=GUARD_DIRECT_TOPIC, namespace=""):
    """A ResolvedRobot as listRobots returns it (core/src/robots.ts:105-116)."""
    return {
        "id": robot_id,
        "name": robot_id,
        "namespace": namespace,
        "cameraTopic": "",
        "kind": "rover",
        "sensors": {"has_realsense": False, "has_lidar": False, "has_arm": False},
        "profile": {"schema": "synapse.profile.v1", "features": ["base"], "bindings": {"cmd_vel": cmd_vel}},
        "safety": {"maxLinearVelocity": 0.3, "maxAngularVelocity": 2.0},
        "source": "config",
    }


def builtin(cap_id, verb, requires=None):
    """A builtin capability as listCapabilitiesWithDiscoverable marks it (discoverable-capabilities.ts:152-159)."""
    entry = {
        "id": cap_id,
        "verb": verb,
        "description": f"FAKE builtin {cap_id}",
        "interruptible": True,
        "source": {"kind": "builtin"},
        "installed": True,
        "discoverable": False,
    }
    return {**entry, "requires": list(requires)} if requires else entry


def external(cap_id, verb, topic, msg_type, requires=("base",)):
    """An installed external_ros_node skill capability (core/src/capabilities.ts:230-252)."""
    return {
        "id": cap_id,
        "verb": verb,
        "description": f"FAKE skill {cap_id}",
        "interruptible": False,
        "blocks_base": True,
        "requires": list(requires),
        "implementation": {"kind": "external_ros_node", "topic": topic, "msg_type": msg_type},
        "source": {"kind": "skill", "skillId": "hive-rc", "package": "fake-hive-rc", "path": "/fake/hive-rc"},
        "installed": True,
        "discoverable": False,
    }


def external_action(cap_id, verb, action, msg_type, requires=("base",)):
    """An installed external_ros_node capability that sends an action goal (core/src/external-capability.ts:181)."""
    entry = external(cap_id, verb, None, msg_type, requires)
    return {**entry, "interruptible": True,
            "implementation": {"kind": "external_ros_node", "action": action, "msg_type": msg_type}}


def external_service(cap_id, verb, service, srv_type, requires=()):
    """An installed external_ros_node capability that calls a service (core/src/external-capability.ts:242)."""
    entry = external(cap_id, verb, None, srv_type, requires)
    return {**entry, "blocks_base": False,
            "implementation": {"kind": "external_ros_node", "service": service, "msg_type": srv_type}}


def in_process(cap_id, verb):
    """An installed skill capability without an external implementation: it runs tool ros2_<id>."""
    return {
        "id": cap_id,
        "verb": verb,
        "description": f"FAKE skill {cap_id}",
        "implementation": {"kind": "in_process"},
        "source": {"kind": "skill", "skillId": "fake-skill", "package": "fake-skill", "path": "/fake/skill"},
        "installed": True,
        "discoverable": False,
    }


def discoverable(cap_id, verb):
    """A marketplace capability (core/src/discoverable-capabilities.ts:107-121)."""
    return {
        "id": cap_id,
        "verb": verb,
        "description": f"FAKE marketplace {cap_id}",
        "requires": [],
        "optional": [],
        "source": {"kind": "skill", "skillId": cap_id, "package": f"fake-{cap_id}"},
        "discoverable": True,
        "installed": False,
        "install_ref": f"synapse/{cap_id}",
    }


DEFAULT_CAPABILITIES = [
    builtin("list_topics", "introspect"),
    builtin("subscribe_once", "read"),
    external("timed_move", "move", "/hive/cmd_vel_timed", "std_msgs/msg/String"),
    discoverable("navigate_to", "navigate"),
]


# ------------------------------------------------------------------------------- answer shapes


def _text(text):
    return types.TextContent(type="text", text=text)


def _doc(value):
    """JSON.stringify output (compact), marked FAKE."""
    return json.dumps({**value, "fake": FAKE}, separators=(",", ":"), ensure_ascii=False)


def _result(*content, error=False):
    return types.CallToolResult(content=list(content), isError=error)


def _tool_error(message):
    return _result(_text(f"FAKE Tool error: {message}"), error=True)


def _normalize(topic):
    """core/src/topic-utils.ts:21-24 with an empty namespace (:58-61)."""
    inner = str(topic).strip().strip("/")
    return f"/{inner}" if inner else "/"


def _publish_topic(raw):
    """The topic ros2_publish publishes to with an empty namespace (tools.ts:1374-1380)."""
    raw = str(raw).strip()
    match = re.match(r"^/([^/]+)/cmd_vel$", raw, re.IGNORECASE)
    if match and not match.group(1).lower().startswith("robot"):
        return f"/robot{match.group(1).replace('-', '')}/cmd_vel"
    return _normalize(raw)


def _robots(scenario):
    return scenario.get("robots", [default_robot()])


def _resolve_robot(scenario, args):
    """core/src/robots.ts:174-206."""
    robots = _robots(scenario)
    raw = args.get("robot_id")
    wanted = raw.strip() if isinstance(raw, str) else ""
    if not wanted:
        active = scenario.get("active_robot_id", robots[0]["id"])
        return next(r for r in robots if r["id"] == active)
    for robot in robots:
        if robot["id"] == wanted:
            return robot
    known = ", ".join(r["id"] for r in robots) or "(none)"
    raise _UnknownRobot(f'FAKE Unknown robot_id "{wanted}". Known ids: {known}. Use ros2_list_robots to discover.')


# ------------------------------------------------------------------------------------- tools


async def _list_robots(scenario, args):
    """tools.ts:1192-1198 and formatRobotsResponse :754-761."""
    robots = _robots(scenario)
    active = scenario.get("active_robot_id", robots[0]["id"] if robots else "default")
    return _result(_text(_doc({"success": True, "total": len(robots), "active_robot_id": active, "robots": robots})))


async def _list_capabilities(scenario, args):
    """tools.ts:1153-1163 and formatCapabilitiesResponse :723-737."""
    _resolve_robot(scenario, args)
    caps = scenario.get("capabilities", DEFAULT_CAPABILITIES)
    kind = [(c.get("source") or {}).get("kind") for c in caps]
    return _result(_text(_doc({
        "success": True,
        "total": len(caps),
        "intrinsic_count": kind.count("builtin"),
        "skill_count": sum(1 for c, k in zip(caps, kind) if k == "skill" and c.get("installed") is not False),
        "discoverable_count": sum(1 for c in caps if c.get("discoverable") is True),
        "capabilities": caps,
    })))


async def _list_topics(scenario, args):
    """tools.ts:1289-1329."""
    topics = scenario.get("topics", [])
    return _result(_text(_doc({
        "success": True,
        "topics": topics[:MAX_TOPICS],
        "total": len(topics),
        "truncated": len(topics) > MAX_TOPICS,
    })))


async def _publish(scenario, args):
    """tools.ts:1356-1398."""
    topic = scenario.get("published_as") or _publish_topic(args["topic"])
    summary = f"FAKE Published to {topic}.\n"
    return _result(_text(summary + _doc({"success": True, "topic": topic, "type": args["type"]})))


async def _subscribe_once(scenario, args):
    """tools.ts:1400-1433: a message, or the truncation notice when the answer is above 8000 characters."""
    topic = _normalize(args["topic"])
    reads = scenario.get("reads", {})
    if topic not in reads:
        await anyio.sleep(args.get("timeout", 5000) / 1000)
        return _tool_error(f"Timeout waiting for message on {topic}")
    text = _doc({"success": True, "topic": topic, "message": reads[topic]})
    if len(text) > MAX_READ_CHARS:
        notice = _doc({"success": True, "topic": topic, "message": TRUNCATED, "originalSize": len(text)})
        text = notice + "\n(FAKE: Use ros2_camera_snapshot for image topics.)"
    return _result(_text(text))


async def _service_call(scenario, args):
    """tools.ts:1435-1447."""
    service = scenario.get("service", {"success": True, "response": {}})
    return _result(_text(_doc({
        "success": service["success"],
        "service": _normalize(args["service"]),
        "response": service.get("response"),
    })))


async def _camera_snapshot(scenario, args):
    """tools.ts:1503-1592: a summary line, then an image item or a text note."""
    snap = scenario.get("snapshot", {})
    width, height = snap.get("width"), snap.get("height")
    size = f" ({width}×{height})" if width is not None and height is not None else ""
    content = [_text(f"FAKE Captured one frame from {snap.get('topic', '/camera/image_raw')}{size}.")]
    data = snap.get("image_b64")
    if data and re.fullmatch(r"[A-Za-z0-9+/=]+", data) and len(data) >= 100:
        content.append(types.ImageContent(type="image", data=data, mimeType=snap.get("mime_type", "image/png")))
    elif data:
        content.append(_text(" (FAKE: image payload was present but not valid base64 or too small.)"))
    else:
        content.append(_text(" (FAKE: no image data received; topic may be idle or transport returned empty.)"))
    return _result(*content)


async def _estop(scenario, args):
    """tools.ts:1660-1688."""
    robot = _resolve_robot(scenario, args)
    estop = scenario.get("estop", {"topic": robot["profile"]["bindings"]["cmd_vel"]})
    if "skipped" in estop:
        return _result(_text(_doc({
            "success": True,
            "robot_id": robot["id"],
            "skipped": estop["skipped"],
            "message": "FAKE Emergency stop skipped: this robot has no mobile base.",
        })))
    return _result(_text(_doc({
        "success": True,
        "robot_id": robot["id"],
        "topic": estop["topic"],
        "message": "FAKE Emergency stop activated. Robot halted.",
    })))


def _step_results(steps, status):
    """Per-step results of core/src/mission.ts:484-754 for a mission that ends with `status`."""
    out = []
    for index, step in enumerate(steps):
        base = {"id": step.get("id"), "capability": step.get("capability"), "duration_ms": 0}
        if status == "ok" or (status == "cancelled" and index == 0):
            out.append({**base, "status": "ok", "inputs": step.get("inputs", {}), "outputs": {"fake": FAKE}})
        elif status == "error" and index == 0:
            failure = "FAKE step failed\nwith a second line, as a tool text can have"
            out.append({**base, "status": "error", "inputs": step.get("inputs", {}), "error": failure})
        else:
            out.append({**base, "status": "skipped" if status == "error" else "cancelled", "inputs": {}})
    return out


def _summary(label, results, status):
    """summariseMission, core/src/mission.ts:779-796."""
    ran = sum(1 for r in results if r["status"] not in ("skipped", "cancelled"))
    if status == "ok":
        return f"FAKE {label}: completed {ran}/{len(results)} step(s) successfully."
    if status == "cancelled":
        left = sum(1 for r in results if r["status"] == "cancelled")
        return f"FAKE {label}: cancelled after {ran} step(s) — {left} remaining step(s) skipped."
    first = next(r for r in results if r["status"] == "error")
    return f'FAKE {label}: failed at step "{first["id"]}" ({first["capability"]}): {first["error"]}.'


_MISSION_ID = re.compile(r"[A-Za-z0-9_-]{8,80}")  # HIVE agent patch v2, tools.ts run_mission
_RUNNING = {}  # mission_id -> {"event": anyio.Event, "reason": str or None}: the missions in flight


def _mission_id(scenario, args):
    """(mission_id, refusal text or None) as patch v2 takes a caller's id; a generated one otherwise."""
    requested = args.get("mission_id")
    mode = scenario.get("run_mission_id", "honour")
    if requested is None or mode != "honour":
        return f"mn_{uuid.uuid4()}", None
    if not isinstance(requested, str) or not _MISSION_ID.fullmatch(requested):
        return None, "mission_id must be 8-80 characters of A-Z a-z 0-9 _ -."
    if requested in _RUNNING:
        return None, f"mission_id {requested} is already running in this server."
    return requested, None


async def _run_mission(scenario, args):
    """tools.ts:902-1057: `${summary}\\n${JSON}`, isError when the status is error (:1053-1056). A running mission
    ends cancelled when mission_cancel names it (core/src/mission-registry.ts)."""
    mission = args.get("mission")
    if not isinstance(mission, dict):
        return _result(_text('FAKE run_mission requires "mission" (this fake compiles no goal).'), error=True)
    if not isinstance(mission.get("steps"), list):
        return _result(_text("FAKE mission.steps must be an array of step objects."), error=True)
    mission_id, refusal = _mission_id(scenario, args)
    if refusal is not None:
        return _result(_text(f"FAKE {refusal}"), error=True)
    behaviour = scenario.get("mission", {})
    running = _RUNNING[mission_id] = {"event": anyio.Event(), "reason": None}
    try:
        with anyio.move_on_after(behaviour.get("delay_s", 0.0)):
            await running["event"].wait()
    finally:
        del _RUNNING[mission_id]
    cancelled = running["event"].is_set()
    status = "cancelled" if cancelled else behaviour.get("status", "ok")
    reason = (running["reason"] or "cancelled") if cancelled else "cancelled"
    results = _step_results(mission["steps"], status)
    summary = _summary(mission.get("name", "Mission"), results, status)
    compact = {
        "status": status,
        "mission_id": mission_id,
        **({"cancellation_reason": reason} if status == "cancelled" else {}),
        "steps_run": sum(1 for r in results if r["status"] not in ("skipped", "cancelled")),
        "steps_total": len(results),
        "duration_ms": 0,
        "summary": summary,
        "steps": results,
    }
    return _result(_text(f"{summary}\n{_doc(compact)}"), error=status == "error")


async def _mission_cancel(scenario, args):
    """tools.ts:797-828."""
    mission_id = args.get("mission_id")
    if not isinstance(mission_id, str) or not mission_id.strip():
        return _result(_text("FAKE mission_cancel requires 'mission_id'."), error=True)
    reason = args.get("reason") if isinstance(args.get("reason"), str) else None
    running = _RUNNING.get(mission_id.strip())
    if running is not None:
        already = running["event"].is_set()
        if not already:
            running["reason"] = reason
            running["event"].set()
        cancel = {"found": True, "already_cancelled": already}
    else:
        cancel = scenario.get("cancel", {"found": False, "already_cancelled": False})
    return _result(_text(_doc({
        "success": True,
        "mission_id": mission_id.strip(),
        "found": cancel["found"],
        "already_cancelled": cancel["already_cancelled"],
        "reason": reason,
    })))


HANDLERS = {
    "ros2_list_robots": _list_robots,
    "ros2_list_capabilities": _list_capabilities,
    "ros2_list_topics": _list_topics,
    "ros2_publish": _publish,
    "ros2_subscribe_once": _subscribe_once,
    "ros2_service_call": _service_call,
    "ros2_camera_snapshot": _camera_snapshot,
    "ros2_estop": _estop,
    "run_mission": _run_mission,
    "mission_cancel": _mission_cancel,
}


# ------------------------------------------------------------------------------------ server


def _record(scenario, name, arguments):
    path = scenario.get("record")
    if not path:
        return
    line = json.dumps({"tool": name, "arguments": arguments}, separators=(",", ":")) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


async def dispatch(scenario, name, arguments):
    """One tools/call: recorded first, then the scenario's switches, then the handler."""
    _record(scenario, name, arguments)
    if name in scenario.get("hang", []):
        await anyio.sleep_forever()
    ending = scenario.get("exit_on", {}).get(name)
    if ending == "exit":
        os._exit(3)
    if ending == "kill":
        os.kill(os.getpid(), signal.SIGKILL)
    if name in scenario.get("is_error", {}):
        return _tool_error(scenario["is_error"][name])
    handler = HANDLERS.get(name)
    if handler is None:
        return _result(_text(f"FAKE Unknown tool: {name}"), error=True)
    try:
        jsonschema.validate(instance=arguments, schema=TOOL_SCHEMAS[name])
    except jsonschema.ValidationError as exc:
        return _result(_text(f"FAKE Input validation error: {exc.message}"), error=True)
    try:
        return await handler(scenario, arguments)
    except _UnknownRobot as exc:
        return _result(_text(str(exc)), error=True)


def load_scenario(environ):
    path = environ.get(SCENARIO_ENV)
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


async def serve(scenario):
    server = Server("FAKE-agenticros")
    hidden = set(scenario.get("hide_tools", []))
    schemas = dict(TOOL_SCHEMAS)
    if scenario.get("run_mission_id") == "absent":
        run = schemas["run_mission"]
        schemas["run_mission"] = {**run, "properties": {k: v for k, v in run["properties"].items() if k != "mission_id"}}
    tools = [
        types.Tool(name=n, description=f"FAKE {n}", inputSchema=s) for n, s in schemas.items() if n not in hidden
    ]

    @server.list_tools()
    async def _list_tools():
        return tools

    @server.call_tool(validate_input=False)
    async def _call_tool(name, arguments):
        return await dispatch(scenario, name, arguments)

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def record_environment(scenario):
    """Writes the environment as execve delivered it (/proc/self/environ: os.environ may already hold what Python
    added itself, such as LC_CTYPE from its C-locale coercion) and the entries of its HOME."""
    path = scenario.get("record_env")
    if not path:
        return
    with open("/proc/self/environ", encoding="utf-8") as handle:
        env = dict(item.split("=", 1) for item in handle.read().split("\0") if "=" in item)
    home = env.get("HOME")
    entries = sorted(os.listdir(home)) if home and os.path.isdir(home) else None
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"env": env, "home_entries": entries}, handle)


if __name__ == "__main__":
    SCENARIO = load_scenario(os.environ)
    record_environment(SCENARIO)
    anyio.run(serve, SCENARIO)
    sys.exit(0)
