"""The only caller of a car's AgenticROS (Synapse) MCP server: one AgenticRos = one car = one server process.

AgenticRos starts the car's stdio MCP server, keeps one mcp ClientSession open and offers typed async calls. Every call
runs under its own timeout, appends exactly one JSON line to the call log (never raw arguments or results), and fails
only with AgenticRosError (code SERVICE_UNAVAILABLE or COMMAND_EXPIRED) or, before anything is sent, with
PublishNotAllowed, MissionNotAllowed or ValueError.

The car keeps its last /cmd_vel for ever and the cmd guard is its only allowed publisher there. No config setting
gates the server's MCP tools (tools.ts:1356-1398), so this module is the gate:
- it calls only the tools of its typed methods (_TOOLS) and refuses any other tool name before the server;
- publish() sends only an exact (topic, type) pair of the per-instance allowlist, and no allowlist can name a cmd_vel
  topic (the server rewrites and normalises names: tools.ts:1374-1380, core/src/topic-utils.ts:21-24); service()
  likewise sends only an exact (name, type) pair of the per-instance service allowlist, empty by default;
- mission() checks the whole mission before sending (the server runs the steps before a refused one): each step the
  way Synapse dispatches it (core/src/mission-bindings.ts:72-79, :147-191), an external_ros_node step only as a
  publish on its manifest topic, and the capabilities that drive the base themselves refused by name;
- start() refuses a server that is not this car's, binds cmd_vel elsewhere or advertises such a capability, and gives
  the server exactly SERVER_ENV: nothing inherited from the agent, a fresh empty HOME per start.

The server never outlives the client: a launcher sets PR_SET_PDEATHSIG (SIGKILL) and execs it in a new session, and
aclose() sends TERM to its process group, then KILL. Its death is noticed at once (end of its output, or its exit) and
fails the calls in flight with SERVICE_UNAVAILABLE. Linux only.

File references are to the pinned Synapse checkout; tools.ts and index.ts are in packages/synapse-claude-code/src.
"""
import base64
import functools
import hashlib
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

import anyio
import mcp.types as types
from anyio.streams.text import TextReceiveStream
from mcp import ClientSession
from mcp.shared.exceptions import McpError
from mcp.shared.message import SessionMessage
from pydantic import ValidationError

SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
COMMAND_EXPIRED = "COMMAND_EXPIRED"

GUARD_TIMED_TOPIC = "/hive/cmd_vel_timed"
GUARD_TIMED_TYPE = "std_msgs/msg/String"
GUARD_DIRECT_TOPIC = "/hive/cmd_vel_in"
GUARD_DIRECT_TYPE = "geometry_msgs/msg/Twist"
GUARD_TIMED_MAX_S = 3.0  # the cmd guard's timed_max_s, fixed in its code (hive_car_stack guard_core.GuardParams)

# The COMPLETE environment of the server; nothing is inherited from the agent. Measured by the agenticros worker
# (finding 5.4): with the real HOME, ~/.synapse/fleet.json replaces the config's robots, ~/.synapse/places.json is read,
# and a config that vanished falls back to ~/.openclaw/openclaw.json. server_spec() fills {node_dir} (the directory of
# the absolute node binary) and {config_path}; start() fills {home}, a fresh empty directory per server, removed when
# the server is gone. SYNAPSE_FLEET_PATH and OPENCLAW_CONFIG name files that cannot exist
# (core/src/fleet-config.ts:18-22, synapse-claude-code/src/config.ts:40-62); SYNAPSE_SKILLS_API is no URL, so
# ros2_list_capabilities never fetches the marketplace, which it does without a timeout
# (core/src/discoverable-capabilities.ts:124-142).
SERVER_ENV = (
    ("PATH", "{node_dir}:/usr/bin:/bin"),
    ("HOME", "{home}"),
    ("SYNAPSE_CONFIG_PATH", "{config_path}"),
    ("SYNAPSE_FLEET_PATH", "/dev/null/no-fleet.json"),
    ("SYNAPSE_SKILLS_API", "no-marketplace"),
    ("SYNAPSE_SKILLS_CACHE", "{home}/skills-cache"),
    ("OPENCLAW_CONFIG", "/dev/null/no-openclaw.json"),
)
_PER_START = tuple(name for name, value in SERVER_ENV if "{home}" in value)  # set by start(), never by a ServerSpec

# Capabilities that drive the base themselves: drive_base publishes the literal /cmd_vel
# (core/src/mission-bindings.ts:34-47); find_object and the follow-me tools publish on teleop.cmdVelTopic, /cmd_vel
# when it is unset (object-detection/src/find-object.ts:337-346, follow-me/depth-loop.ts:415-424, tools.ts:1696).
_BASE_BYPASS = frozenset({
    "drive_base", "find_object", "follow_person",
    "follow_me_start", "follow_me_stop", "follow_me_set_distance", "follow_me_set_target",
})
# The only tools this client calls: those of its typed methods and of start()'s checks. No config setting gates MCP
# tools (finding 5.5: under the generated configs ros2_publish still reaches /cmd_vel), so no other name is ever sent.
_TOOLS = frozenset({
    "ros2_list_robots", "ros2_list_capabilities", "ros2_list_topics", "ros2_subscribe_once", "ros2_camera_snapshot",
    "ros2_publish", "ros2_estop", "ros2_service_call", "run_mission", "mission_cancel",
})
# A11: the only tools a PeerSensing session calls (a verification source's camera, read for another body), and the
# capability allowlist its server's config must hold (scripts/gen_agenticros_config.py writes <id>.peer.json).
PEER_TOOLS = frozenset({"ros2_camera_snapshot", "ros2_subscribe_once"})
PEER_CAPABILITIES = ("subscribe_once", "take_snapshot")
_TOPIC =re.compile(r"/[A-Za-z0-9_]+(?:/[A-Za-z0-9_]+)*")
_MSG_TYPE = re.compile(r"[A-Za-z][A-Za-z0-9_]*/msg/[A-Za-z][A-Za-z0-9_]*")
_MISSION_ID = re.compile(r"[A-Za-z0-9_-]{8,80}")  # run_mission's mission_id (AgenticROS HIVE agent patch v2)
_SRV_TYPE = re.compile(r"[A-Za-z][A-Za-z0-9_]*/srv/[A-Za-z][A-Za-z0-9_]*")
_ROBOT_ID = re.compile(r"[a-z][a-z0-9_]*")
# The server's timeout texts: tools.ts:1096, :1388, :1419; core/src/transport/rosbridge/client.ts:164, :310;
# core/src/external-capability.ts:308.
_TIMEOUT_TEXT = re.compile(r"timeout waiting|timed out", re.IGNORECASE)
# The car's rosbridge cannot be reached (core/src/transport/rosbridge/client.ts:164, :269): the car never got the
# command, so SERVICE_UNAVAILABLE even though the text says "timed out".
_UNREACHABLE_TEXT = re.compile(r"connection to \S+ timed out|not connected to rosbridge", re.IGNORECASE)
_SNAPSHOT_TEXT = re.compile(r"Captured one frame from (\S+?)(?: \((\d+)×(\d+)\))?\.(?:\s|$)")  # tools.ts:1503-1592
_TRUNCATED = "[truncated: message too large]"  # tools.ts:1422-1431
_STEP_KEYS = frozenset({"id", "capability", "inputs", "on_fail", "retry"})  # core/src/mission.ts:116-150
_RETRY_KEYS = frozenset({"max_attempts", "backoff_ms", "backoff_multiplier"})
_STREAM_ERRORS = (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream)
_LOG_MESSAGE_MAX = 300
_STATUS_WAIT_S = 0.5  # how long a failed call waits for a dead server's exit status
_DRAIN_S = 0.5  # how long the exit watcher waits for a dead server's last output
_LOG = logging.getLogger(__name__)

# Run as `python -I -S -c _LAUNCHER <agent pid> <environment as JSON> <command...>`: asks the kernel for SIGKILL when
# the agent thread that started it ends, checks that the agent did not end before that, then becomes the server with
# exactly that environment (execve keeps the pid and the death signal; the launcher's own environment may already hold
# what Python added itself, such as LC_CTYPE from its C-locale coercion).
_LAUNCHER = """\
import ctypes, json, os, signal, sys
libc = ctypes.CDLL(None, use_errno=True)
zero = ctypes.c_ulong(0)
if libc.prctl(1, ctypes.c_ulong(signal.SIGKILL), zero, zero, zero) != 0:
    sys.exit("agenticros launcher: prctl(PR_SET_PDEATHSIG) failed with errno %d" % ctypes.get_errno())
if os.getppid() != int(sys.argv[1]):
    sys.exit("agenticros launcher: the agent ended before its server started")
os.execve(sys.argv[3], sys.argv[3:], json.loads(sys.argv[2]))
"""


# The checks the value types below need when they are defined (Timeouts() is AgenticRos's default argument).


def _is_finite_number(value):
    """True for an int or float (not bool) that is a finite float (as guard_core._finite)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _require_seconds(name, value):
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number of seconds, not {_short(value)}")


def _kind(value):
    return type(value).__name__


def _short(value, limit=80):
    """repr(value), cut to limit characters."""
    try:
        text = repr(value)
    except ValueError:  # an int beyond the str conversion limit
        text = f"<{_kind(value)}>"
    return text if len(text) <= limit else text[: limit - 3] + "..."


class AgenticRosError(Exception):
    """A call the car did not get or did not answer in time: .code is SERVICE_UNAVAILABLE or COMMAND_EXPIRED."""

    def __init__(self, code, tool, message):
        super().__init__(f"{code}: {tool}: {message}" if tool else f"{code}: {message}")
        self.code = code
        self.tool = tool
        self.message = message


class PublishNotAllowed(ValueError):
    """A publish outside the allowlist, refused before anything is sent to the server."""


class MissionNotAllowed(ValueError):
    """A mission step that could publish outside the allowlist or drive the base itself, refused before sending."""


class ServiceNotAllowed(ValueError):
    """A service call outside the service allowlist, refused before anything is sent to the server."""


class _ToolNotAllowed(ValueError):
    """A tool outside _TOOLS. No public method can name one; the shared call path refuses it before the server."""


class _BadAnswer(Exception):
    """An answer of the server that does not have the shape of its handler in tools.ts."""


@dataclass(frozen=True)
class Timeouts:
    """Bounds in seconds, one per method. read and snapshot add theirs to the timeout they pass to the server, and
    mission() can override its own per call. publish stays above the server's 10 s first rosbridge connect
    (core/src/transport/rosbridge/client.ts:159-165), so a failed connect is reported before our bound runs out."""

    start: float = 20.0
    capabilities: float = 10.0
    topics: float = 10.0
    read: float = 2.0
    snapshot: float = 5.0
    publish: float = 15.0
    estop: float = 5.0
    service: float = 10.0
    mission: float = 60.0
    cancel: float = 5.0
    stop: float = 3.0

    def __post_init__(self):
        for field in fields(self):
            _require_seconds(f"Timeouts.{field.name}", getattr(self, field.name))


@dataclass(frozen=True)
class ServerSpec:
    """How to start one car's server: command[0] is an absolute program, command[-1] its entry file. env is its
    COMPLETE environment except HOME and SYNAPSE_SKILLS_CACHE, which start() sets to a fresh directory per server;
    it must name config_path as SYNAPSE_CONFIG_PATH."""

    command: tuple
    config_path: Path
    cwd: Path
    env: Mapping

    def __post_init__(self):
        command = tuple(self.command) if isinstance(self.command, (tuple, list)) else ()
        if len(command) < 2 or not all(isinstance(part, str) and part for part in command):
            raise ValueError(
                "ServerSpec.command must be (program, ..., entry file) as non-empty strings, "
                f"not {_short(self.command)}"
            )
        if not os.path.isabs(command[0]):
            raise ValueError(
                f"ServerSpec.command[0] must be an absolute path (server_spec() resolves node), not {command[0]}"
            )
        if not isinstance(self.env, Mapping) or not all(
            isinstance(name, str) and isinstance(value, str) for name, value in self.env.items()
        ):
            raise ValueError("ServerSpec.env must map variable names to string values")
        per_start = sorted(set(self.env) & set(_PER_START))
        if per_start:
            raise ValueError(
                f"ServerSpec.env must not set {', '.join(per_start)}: start() sets them to a fresh directory per server"
            )
        if self.env.get("SYNAPSE_CONFIG_PATH") != str(self.config_path):
            raise ValueError(
                f"ServerSpec.env must set SYNAPSE_CONFIG_PATH to config_path ({self.config_path}): the server reads "
                "its config from there"
            )
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "config_path", Path(self.config_path))
        object.__setattr__(self, "cwd", Path(self.cwd))
        object.__setattr__(self, "env", MappingProxyType(dict(self.env)))


@dataclass(frozen=True)
class Capability:
    """One installed capability as ros2_list_capabilities reports it (core/src/capabilities.ts:230-252)."""

    id: str
    verb: str
    description: str
    requires: tuple
    interruptible: Optional[bool]
    blocks_base: Optional[bool]
    source_kind: Optional[str]
    implementation: Optional[Mapping]

    def __post_init__(self):
        if self.implementation is not None:
            object.__setattr__(self, "implementation", MappingProxyType(dict(self.implementation)))


@dataclass(frozen=True)
class TopicInfo:
    name: str
    type: str


@dataclass(frozen=True)
class TopicList:
    """The topics the server listed: at most 50 of total (tools.ts:1291)."""

    topics: tuple
    total: int
    truncated: bool


@dataclass(frozen=True)
class ReadResult:
    """One message. A read the server truncated has message None, truncated True and the size it reported."""

    topic: str
    message: Any
    truncated: bool
    original_size: Optional[int]


@dataclass(frozen=True)
class Snapshot:
    """One camera frame; width and height are None when the server did not report them."""

    topic: str
    width: Optional[int]
    height: Optional[int]
    mime_type: str
    data: bytes


@dataclass(frozen=True)
class EstopResult:
    """The server took the stop for topic, the cmd guard's input (a skipped or misdirected stop raises instead)."""

    topic: str


@dataclass(frozen=True)
class ServiceResult:
    success: bool
    response: Any


@dataclass(frozen=True)
class MissionResult:
    """The server's structured mission result. status is ok, error or cancelled (core/src/mission.ts:210); whether
    the mission did what was wanted is for the caller's verifier to judge."""

    status: str
    summary: str
    steps: tuple
    raw: Mapping


@dataclass(frozen=True)
class CancelResult:
    found: bool
    already_cancelled: bool


def server_spec(server_js, config_path, repo_root, environ):
    """The ServerSpec of one car's server: [<absolute node>, server_js] in repo_root (the config's skillPaths are
    relative to it), environment SERVER_ENV. environ is only searched for node (its PATH): nothing of it is passed
    on. All three paths must be absolute."""
    for name, path in (("server_js", server_js), ("config_path", config_path), ("repo_root", repo_root)):
        if not Path(path).is_absolute():
            raise ValueError(f"{name} must be an absolute path, not {path}")
    node = shutil.which("node", path=environ.get("PATH", ""))
    if node is None:
        raise ValueError("node is not on PATH: install it with nvm and source ~/.nvm/nvm.sh before starting the agent")
    node = os.path.abspath(node)
    values = {"node_dir": os.path.dirname(node), "config_path": str(config_path)}
    env = {name: value.format(**values) for name, value in SERVER_ENV if name not in _PER_START}
    return ServerSpec(command=(node, str(server_js)), config_path=Path(config_path), cwd=Path(repo_root), env=env)


def publish_allowlist_for(gripper_topic, gripper_type):
    """The cmd guard's two inputs, plus the car's gripper topic when it has one (give topic and type, or neither)."""
    allowlist = {GUARD_TIMED_TOPIC: GUARD_TIMED_TYPE, GUARD_DIRECT_TOPIC: GUARD_DIRECT_TYPE}
    if gripper_topic is None and gripper_type is None:
        return allowlist
    if gripper_topic is None or gripper_type is None:
        raise ValueError("give the gripper topic and its message type both or neither")
    _check_allowlist_entry(gripper_topic, gripper_type)
    if gripper_topic in allowlist:
        raise ValueError(f"the gripper topic {gripper_topic} is a cmd guard input: give the gripper's own topic")
    return {**allowlist, gripper_topic: gripper_type}


def timed_move_message(v, w, duration_s, seq):
    """The std_msgs/msg/String message for GUARD_TIMED_TOPIC: {"data": JSON text with exactly v, w, duration_s, seq}.

    Pure. Raises ValueError for what the guard refuses as malformed (guard_core._parse_timed): v, w and duration_s
    must be finite numbers (bool is not one), 0 < duration_s <= GUARD_TIMED_MAX_S, seq an int >= 1 (take it from a
    SeqSource). It does not clamp: the guard applies the car's caps and floor."""
    for name, value in (("v", v), ("w", w), ("duration_s", duration_s)):
        if not _is_finite_number(value):
            raise ValueError(f"{name} must be a finite number (bool is not one), not {_short(value)}")
    if not 0 < duration_s <= GUARD_TIMED_MAX_S:
        raise ValueError(f"duration_s must be in (0, {GUARD_TIMED_MAX_S}] seconds, not {duration_s!r}")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
        raise ValueError(f"seq must be an int >= 1 (take it from a SeqSource), not {_short(seq)}")
    payload = {"v": float(v), "w": float(w), "duration_s": float(duration_s), "seq": int(seq)}
    return {"data": json.dumps(payload, allow_nan=False)}


def _wall_clock_ms():
    return time.time_ns() // 1_000_000


class SeqSource:
    """seq values for the cmd guard's timed input, strictly increasing within one instance.

    The guard ignores a re-sent seq and refuses a lower one as stale_seq (guard_core.on_timed). next() returns the clock
    in milliseconds, or one more than its previous value when the clock has not moved past that: two calls in the same
    millisecond still give two increasing values. So a later instance (a restarted agent) starts above every value an
    earlier one sent, as long as the wall clock did not go back in between and the earlier instance did not run ahead
    of the clock (more than one value per millisecond on average). If the clock goes back (an NTP step), the guard
    refuses the new values as stale_seq until the clock passes the old ones. clock_ms is injectable for tests: a
    function returning int milliseconds, the wall clock by default."""

    def __init__(self, clock_ms=_wall_clock_ms):
        self._clock_ms = clock_ms
        self._last = 0

    def next(self):
        now = self._clock_ms()
        if isinstance(now, bool) or not isinstance(now, int) or now < 1:
            raise ValueError(f"clock_ms must return a positive int number of milliseconds, not {_short(now)}")
        self._last = max(self._last + 1, now)
        return self._last


@dataclass(frozen=True)
class _Server:
    """One started server: what start() entered (stack), the process, its session, the two events of its end and the
    fresh HOME it was given."""

    stack: AsyncExitStack
    process: Any
    session: ClientSession
    stdout_done: anyio.Event
    ended: anyio.Event
    home: Path

    def alive(self):
        return self.process.returncode is None and not self.stdout_done.is_set() and not self.ended.is_set()


class AgenticRos:
    """One car's AgenticROS server and its MCP session, as an async context manager.

    start() and aclose() must run in the same task, and start() not inside a cancel scope or task group that ends
    before aclose(): the session's task groups live in that task from start() to aclose(). Use `async with` in a task
    that lives as long as the car is driven. Calls may come from any task and may overlap (there is no lock)."""

    _tools = _TOOLS  # the gate of _call(): any other tool name raises before the server

    def __init__(self, robot_id, server, *, log_path, publish_allowlist, cmd_vel_binding=GUARD_DIRECT_TOPIC,
                 timeouts=Timeouts(), service_allowlist=MappingProxyType({})):
        _check_session(robot_id, server, timeouts)
        allowlist = _checked_allowlist(publish_allowlist)
        if not isinstance(cmd_vel_binding, str) or allowlist.get(cmd_vel_binding) != GUARD_DIRECT_TYPE:
            raise ValueError(
                f"cmd_vel_binding must be a {GUARD_DIRECT_TYPE} topic of the publish allowlist (the cmd guard input "
                f"the server's estop publishes on), not {_short(cmd_vel_binding)}"
            )
        self._setup(robot_id, server, log_path, timeouts, allowlist, _checked_service_allowlist(service_allowlist),
                    cmd_vel_binding)

    def _setup(self, robot_id, server, log_path, timeouts, allowlist, services, binding):
        self._robot_id = robot_id
        self._spec = server
        self._log_path = Path(log_path)
        self._allowlist = allowlist
        self._services = services
        self._binding = binding
        self._timeouts = timeouts
        self._server = None
        self._ready = False
        self._advertised = MappingProxyType({})
        self._mission_ids = False  # run_mission takes a caller's mission_id (AgenticROS HIVE agent patch v2)

    @property
    def robot_id(self):
        return self._robot_id

    @property
    def pid(self):
        """The server's pid while it runs; None before start(), after aclose() and once it died."""
        server = self._server
        return server.process.pid if server is not None and self._ready and server.alive() else None

    @property
    def stderr_path(self):
        """The file the server's stderr is appended to, next to the call log."""
        return self._log_path.with_suffix(".stderr.log")

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *exc_info):
        await self.aclose()

    async def start(self):
        """Start the server (after stopping what is left of an earlier one), open and initialise its session, and check
        with tools that need no ROS transport that it is this car's and cannot go around the cmd guard, all within
        Timeouts.start. A failure stops the server and raises AgenticRosError(SERVICE_UNAVAILABLE), saying what to
        fix."""
        await self._stop()
        self._preflight()
        server = await self._spawn()
        self._server = server
        try:
            with anyio.fail_after(self._timeouts.start):
                self._advertised = await self._checked_server(server)
        except Exception as exc:
            error = await self._start_error(server, exc)
            await self._stop()
            raise error from None
        except BaseException:
            await self._stop()
            raise
        self._ready = True

    async def aclose(self):
        """Stop the server: TERM to its process group, KILL after Timeouts.stop. Calling it again does nothing."""
        await self._stop()

    async def capabilities(self):
        """What is installed and advertised for this robot: marketplace (discoverable) and uninstalled entries are
        dropped."""
        return await self._list_capabilities(None)

    async def topics(self):
        return await self._call("ros2_list_topics", {}, _fixed(self._timeouts.topics), _parse_topics)

    async def read(self, topic, type, timeout_ms):
        """One message of topic (ros2_subscribe_once). A truncated answer never pretends to carry data."""
        raw = {"topic": topic, "type": type, "timeout": timeout_ms}
        return await self._call("ros2_subscribe_once", raw, self._prepare_read, _parse_read)

    async def snapshot(self, *, timeout_ms=10000):
        """One frame of the camera the server's config binds as camera.rgb (no topic argument)."""
        raw = {"timeout": timeout_ms}
        return await self._call("ros2_camera_snapshot", raw, self._prepare_snapshot, _parse_snapshot)

    async def publish(self, topic, type, msg):
        """Publish msg (a ROS message as a mapping) on topic. Only an exact (topic, type) pair of the allowlist is sent:
        anything else raises PublishNotAllowed and nothing reaches the server."""
        raw = {"topic": topic, "type": type, "message": msg}
        return await self._call("ros2_publish", raw, self._prepare_publish, functools.partial(_parse_publish, topic))

    async def estop(self):
        """Zero velocity on the cmd guard's input (ros2_estop). It does not cancel a running mission (tools.ts:360),
        and the server sends its zeros without waiting for them (core/src/safety.ts:310-316): a result proves that the
        server took the stop, not that the car got it."""
        return await self._call("ros2_estop", {}, _fixed(self._timeouts.estop), self._parse_estop)

    async def service(self, name, type, args=None):
        """Call a ROS service (ros2_service_call). Only an exact (name, type) pair of the service allowlist is sent
        (a service can make a car act): anything else raises ServiceNotAllowed and nothing reaches the server."""
        raw = {"service": name, "type": type} if args is None else {"service": name, "type": type, "args": args}
        return await self._call("ros2_service_call", raw, self._prepare_service, _parse_service)

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        """Run a mission given as steps, never the natural-language goal form, and return (mission_id, MissionResult)
        whatever its status. Every step is checked before sending (MissionNotAllowed names the step). If timeout_s
        (default Timeouts.mission) runs out, the mission may still run in the server: stop the car with estop().

        mission_id (8-80 of A-Z a-z 0-9 _ -) names the mission before it runs, so that cancel(mission_id) can end
        it while it runs. Only a server with AgenticROS HIVE agent patch v2 takes one (MissionNotAllowed
        otherwise); a server that runs the mission under another id is SERVICE_UNAVAILABLE. A named mission whose
        caller gives up on it (the call is cancelled, or timeout_s runs out) is cancelled in the server by its id
        (mission_cancel, shielded, within Timeouts.cancel) before the cancellation or COMMAND_EXPIRED goes on: a
        Nav2 goal never outlives the skill that sent it. Any other failure (a refusal such as "already running")
        cancels nothing, so a mission_id must be unique per run: the refused call's id is another caller's."""
        mission = {"robot_id": self._robot_id, "steps": steps}
        raw = {"mission": mission if name is None else {"name": name, **mission}}
        prepare = functools.partial(self._prepare_mission, timeout_s=timeout_s)
        if mission_id is None:
            return await self._call("run_mission", raw, prepare, _parse_mission, allow_error=True)
        raw = {**raw, "mission_id": mission_id}
        parse = functools.partial(_parse_named_mission, mission_id)
        try:
            return await self._call("run_mission", raw, prepare, parse, allow_error=True)
        except anyio.get_cancelled_exc_class():
            await self._cancel_given_up(mission_id, "the agent cancelled the mission")
            raise
        except AgenticRosError as exc:
            if exc.code != COMMAND_EXPIRED:
                raise
            found = await self._cancel_given_up(mission_id, "the mission outlasted its timeout")
            raise AgenticRosError(COMMAND_EXPIRED, "run_mission", _named_expired_text(exc.message, mission_id,
                                                                                      found)) from None

    async def _cancel_given_up(self, mission_id, reason):
        """mission_cancel of a named mission its caller gave up on, shielded from the caller's cancellation and
        bounded by Timeouts.cancel. True when the server found the mission. A failure is in the call log and never
        raised: the caller's own cancellation or error stands."""
        with anyio.CancelScope(shield=True):
            try:
                result = await self.cancel(mission_id, reason=reason)
            except Exception:  # noqa: BLE001 - logged by _call; the caller's end is the error that matters
                return False
        return bool(result.found)

    async def cancel(self, mission_id, reason=None):
        """Ask the server to cancel the mission mission_id (mission_cancel).

        A mission started with mission(..., mission_id=X) on a patch v2 server is cancelled by X while it runs: the
        server aborts its running step (a Nav2 goal through the action's cancel) and the mission ends "cancelled".
        Without patch v2, Synapse gives a mission's id only in run_mission's final result (tools.ts:1011-1056) and
        no tool lists running missions (core/src/mission-registry.ts:157-164 has no caller), so cancel() can only
        name a mission that already ended (found is then False). estop() stops the car either way (it does not
        cancel the mission); aclose() ends every mission with the server."""
        raw = {"mission_id": mission_id} if reason is None else {"mission_id": mission_id, "reason": reason}
        return await self._call("mission_cancel", raw, self._prepare_cancel, _parse_cancel)

    # ----------------------------------------------------------------------------------------- start and stop

    def _preflight(self):
        spec = self._spec
        entry = Path(spec.command[-1])
        if not entry.is_file():
            raise _cannot_start(f"the server file {entry} does not exist: build it with agenticros/build.sh")
        if not spec.config_path.is_file():
            raise _cannot_start(
                f"the car config {spec.config_path} does not exist: generate it with scripts/gen_agenticros_config.py"
            )
        if not spec.cwd.is_dir():
            raise _cannot_start(f"the server's working directory {spec.cwd} does not exist")
        program = Path(spec.command[0])
        if not program.is_file() or not os.access(program, os.X_OK):
            raise _cannot_start(f"{program} is not an executable file: give the absolute node (server_spec() finds it)")
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    async def _spawn(self):
        spec = self._spec
        try:
            home = Path(tempfile.mkdtemp(prefix="hive-agenticros-home-"))
        except OSError as exc:
            raise _cannot_start(f"no fresh HOME for the server: {exc}") from None
        env = {**spec.env, **{name: value.format(home=home) for name, value in SERVER_ENV if name in _PER_START}}
        argv = [sys.executable, "-I", "-S", "-c", _LAUNCHER, str(os.getpid()), json.dumps(env), *spec.command]
        try:
            with open(self.stderr_path, "ab") as errlog:
                errlog.write(f"--- {time.strftime('%Y-%m-%dT%H:%M:%S%z')}: the agent starts the server ---\n".encode())
                errlog.flush()
                process = await anyio.open_process(
                    argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errlog, cwd=spec.cwd, env=env,
                    start_new_session=True,
                )
        except OSError as exc:
            _remove_home(home)
            raise _cannot_start(f"{spec.command[0]} did not start: {exc}") from None
        return await _open_session(process, home)

    async def _checked_server(self, server):
        """The advertised capabilities of a server that is this car's and cannot go around the cmd guard."""
        await server.session.initialize()
        tools = {tool.name: tool for tool in (await server.session.list_tools()).tools}
        offered = set(tools)
        missing = sorted(_TOOLS - offered)
        if missing:
            raise _cannot_start(f"the server offers no {', '.join(missing)}: is it AgenticROS at the pinned version?")
        self._mission_ids = _takes_mission_id(tools["run_mission"])
        robots = await self._call(
            "ros2_list_robots", {}, _fixed(self._timeouts.capabilities), _parse_robots, server=server
        )
        problem = self._robots_problem(robots)
        if problem is not None:
            raise _cannot_start(problem)
        capabilities = await self._list_capabilities(server)
        problem = _capabilities_problem(capabilities)
        if problem is not None:
            raise _cannot_start(problem)
        return MappingProxyType({capability.id: capability for capability in capabilities})

    def _robots_problem(self, robots):
        """Why the server's robots are not exactly this car, bound to the cmd guard; None when they are."""
        config = self._spec.config_path
        if len(robots) != 1:
            return f"the server lists {len(robots)} robots, a car's exactly one ({self._robot_id}): check {config}"
        robot = robots[0]
        if robot.get("id") != self._robot_id:
            return f"the server's robot is {_short(robot.get('id'))}, not {self._robot_id}: {config} is another car's"
        if robot.get("namespace") not in ("", None):
            return (
                f"robot {self._robot_id} has namespace {_short(robot.get('namespace'))}: it must be empty, a namespace "
                "prefixes every topic (core/src/topic-utils.ts:58-65)"
            )
        binding = _nested(robot, "profile", "bindings", "cmd_vel")
        if binding != self._binding:
            return (
                f"robot {self._robot_id} binds cmd_vel to {_short(binding)}, not to the cmd guard input "
                f"{self._binding}: fix profile.bindings.cmd_vel in {config}"
            )
        return None

    async def _start_error(self, server, exc):
        """The AgenticRosError(SERVICE_UNAVAILABLE) of a start that failed with exc."""
        if isinstance(exc, AgenticRosError):
            return exc if exc.tool is None else _cannot_start(f"{exc.tool}: {exc.message}")
        if isinstance(exc, TimeoutError):
            return _cannot_start(
                f"the start did not complete within {self._timeouts.start:g} s (the server's stderr: "
                f"{self.stderr_path})"
            )
        if isinstance(exc, McpError) and exc.error.code != types.CONNECTION_CLOSED:
            return _cannot_start(f"the server refused the MCP handshake: {_short_text(exc.error.message, 200)}")
        if isinstance(exc, (McpError, *_STREAM_ERRORS)):
            return _cannot_start(self._death_text(await self._wait_end(server)))
        return _cannot_start(f"{type(exc).__name__}: {_short_text(str(exc), 200)}")

    async def _stop(self):
        server, self._server, self._ready = self._server, None, False
        self._advertised = MappingProxyType({})
        self._mission_ids = False
        if server is None:
            return
        with anyio.CancelScope(shield=True):
            await _terminate(server.process, self._timeouts.stop)
        await server.stack.aclose()
        _remove_home(server.home)

    # ------------------------------------------------------------------------------------------------ calls

    async def _call(self, tool, raw, prepare, parse, *, server=None, allow_error=False):
        """One tool call, logged whatever happens. prepare(raw) checks the arguments and returns (the arguments to
        send, the timeout in seconds); parse(result) makes the method's value of the answer."""
        started = time.monotonic()
        failure = None
        try:
            if tool not in self._tools:
                raise _ToolNotAllowed(
                    f"tool {_short(tool)} is not one this client calls ({', '.join(sorted(self._tools))})"
                )
            arguments, timeout_s = prepare(raw)
            result = await self._send(tool, arguments, timeout_s, server or self._live(tool), allow_error)
            return _parsed(tool, parse, result)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            self._log_call(tool, raw, started, failure)

    def _live(self, tool):
        server = self._server
        if server is None or not self._ready:
            raise AgenticRosError(SERVICE_UNAVAILABLE, tool, "the server is not running: call start() first")
        if not server.alive():
            raise AgenticRosError(SERVICE_UNAVAILABLE, tool, f"{self._death_text(server)}; call start() to restart it")
        return server

    async def _send(self, tool, arguments, timeout_s, server, allow_error):
        try:
            with anyio.fail_after(timeout_s):
                result = await server.session.call_tool(tool, arguments)
        except TimeoutError:
            raise AgenticRosError(COMMAND_EXPIRED, tool, _expired_text(tool, timeout_s)) from None
        except McpError as exc:
            if exc.error.code != types.CONNECTION_CLOSED:
                text = f"the server refused the call: {_short_text(exc.error.message, 200)}"
                raise AgenticRosError(SERVICE_UNAVAILABLE, tool, text) from None
            raise await self._died(server, tool) from None
        except _STREAM_ERRORS:
            raise await self._died(server, tool) from None
        except ValidationError:
            raise AgenticRosError(SERVICE_UNAVAILABLE, tool, "the answer is no MCP tool result") from None
        if result.isError and not allow_error:
            raise _tool_error(tool, result)
        return result

    async def _wait_end(self, server):
        with anyio.move_on_after(_STATUS_WAIT_S):
            await server.ended.wait()
        return server

    async def _died(self, server, tool):
        server = await self._wait_end(server)
        return AgenticRosError(SERVICE_UNAVAILABLE, tool, f"{self._death_text(server)}; call start() to restart it")

    def _death_text(self, server):
        code = server.process.returncode
        if code is None:
            how = f"closed its output (pid {server.process.pid} still runs)"
        elif code < 0:
            how = f"exited on signal {_signal_name(-code)}"
        else:
            how = f"exited with status {code}"
        return f"the server {how}; its stderr is in {self.stderr_path}"

    def _log_call(self, tool, raw, started, failure):
        line = {
            "ts": round(time.time(), 3),
            "robot_id": self._robot_id,
            "tool": tool,
            "args_digest": _digest(raw),
            "ms": round((time.monotonic() - started) * 1000, 1),
            "ok": failure is None,
            "error": None if failure is None else _log_error(failure),
            **self._log_extra(),
        }
        try:
            _append_line(self._log_path, json.dumps(line) + "\n")
        except OSError as exc:
            _LOG.error("could not write the call log %s: %s", self._log_path, exc)

    def _log_extra(self):
        """Keys a subclass adds to each call-log line; none for a car's own session."""
        return {}

    async def _list_capabilities(self, server):
        raw = {"robot_id": self._robot_id}
        return await self._call(
            "ros2_list_capabilities", raw, _fixed(self._timeouts.capabilities), _parse_capabilities, server=server
        )

    def _prepare_read(self, raw):
        _require_name("topic", raw["topic"], _TOPIC, "/scan")
        _require_name("type", raw["type"], _MSG_TYPE, "sensor_msgs/msg/LaserScan")
        _require_ms("timeout_ms", raw["timeout"])
        return dict(raw), raw["timeout"] / 1000 + self._timeouts.read

    def _prepare_snapshot(self, raw):
        _require_ms("timeout_ms", raw["timeout"])
        return dict(raw), raw["timeout"] / 1000 + self._timeouts.snapshot

    def _prepare_publish(self, raw):
        topic, msg_type = _json_value("topic", raw["topic"]), _json_value("type", raw["type"])
        problem = self._allowlist_problem(topic, msg_type)
        if problem is not None:
            raise PublishNotAllowed(f"publish refused: {problem}")
        message = _json_value("message", raw["message"])
        if not isinstance(message, dict):
            raise ValueError(f"msg must be a ROS message as a mapping, not a {_kind(raw['message'])}")
        return {"topic": topic, "type": msg_type, "message": message}, self._timeouts.publish

    def _prepare_service(self, raw):
        name, srv_type = _json_value("name", raw["service"]), _json_value("type", raw["type"])
        if not isinstance(name, str) or self._services.get(name) != srv_type:
            allowed = ", ".join(sorted(self._services)) or "nothing"
            raise ServiceNotAllowed(
                f"service call refused: {_short(name)} with type {_short(srv_type)} is not in the service allowlist "
                f"(allowed: {allowed})"
            )
        if "args" not in raw:
            return {"service": name, "type": srv_type}, self._timeouts.service
        args = _json_value("args", raw["args"])
        if not isinstance(args, dict):
            raise ValueError(f"args must be a mapping of the request's fields, not a {_kind(raw['args'])}")
        return {"service": name, "type": srv_type, "args": args}, self._timeouts.service

    def _prepare_mission(self, raw, timeout_s):
        bound = self._timeouts.mission if timeout_s is None else timeout_s
        _require_seconds("timeout_s", bound)
        mission = raw["mission"]
        if "name" in mission and (not isinstance(mission["name"], str) or not mission["name"].strip()):
            raise ValueError(f"name must be a non-empty string, not {_short(mission['name'])}")
        named = {}
        if "mission_id" in raw:
            mission_id = raw["mission_id"]
            if not isinstance(mission_id, str) or not _MISSION_ID.fullmatch(mission_id):
                raise ValueError(f"mission_id must be 8-80 characters of A-Z a-z 0-9 _ -, not {_short(mission_id)}")
            if not self._mission_ids:
                raise MissionNotAllowed(
                    "mission refused: this server's run_mission takes no mission_id (AgenticROS HIVE agent patch v2 "
                    "is not applied: agenticros/build.sh)"
                )
            named = {"mission_id": mission_id}
        return {"mission": {**mission, "steps": self._checked_steps(mission["steps"])}, **named}, bound

    def _prepare_cancel(self, raw):
        mission_id = raw["mission_id"]
        if not isinstance(mission_id, str) or not mission_id.strip():
            raise ValueError(f"mission_id must be the non-empty id run_mission returned, not {_short(mission_id)}")
        if not isinstance(raw.get("reason", ""), str):
            raise ValueError(f"reason must be a string, not {_kind(raw['reason'])}")
        return dict(raw), self._timeouts.cancel

    def _parse_estop(self, result):
        doc = _json_doc(_text_of(result))
        if "skipped" in doc:
            raise AgenticRosError(
                SERVICE_UNAVAILABLE, "ros2_estop",
                f"the server skipped the stop ({_short(doc['skipped'])}): its robot profile has no base feature, so "
                "no zero was sent (core/src/safety.ts:294-296)",
            )
        if doc.get("topic") != self._binding:
            raise AgenticRosError(
                SERVICE_UNAVAILABLE, "ros2_estop",
                f"the stop went to {_short(doc.get('topic'))}, not to the cmd guard input {self._binding}",
            )
        return EstopResult(topic=self._binding)

    # ------------------------------------------------------------------------------------------- the gate

    def _allowlist_problem(self, topic, msg_type):
        """Why publishing msg_type on topic is refused; None only for an exact (topic, type) pair of the allowlist."""
        if not isinstance(topic, str) or topic not in self._allowlist:
            return f"{_short(topic)} is not a topic of the publish allowlist ({', '.join(sorted(self._allowlist))})"
        if msg_type != self._allowlist[topic]:
            return f"{topic} takes {self._allowlist[topic]} in the publish allowlist, not {_short(msg_type)}"
        return None

    def _checked_steps(self, steps):
        """The steps as they will be sent (after a JSON round trip), every one checked."""
        try:
            steps = _json_value("steps", steps)
        except ValueError as exc:
            raise MissionNotAllowed(f"mission refused: {exc}") from None
        problem = _steps_shape_problem(steps)
        for step in steps if problem is None else ():
            problem = self._step_problem(step)
            if problem is not None:
                break
        if problem is not None:
            raise MissionNotAllowed(f"mission refused: {problem}")
        return steps

    def _step_problem(self, step):
        sid, capability, inputs = step["id"], step["capability"], step.get("inputs", {})
        if capability in _BASE_BYPASS:
            return (
                f"step {sid} uses {capability}, which can drive the base around the cmd guard (refused by name, "
                "whatever the server advertises)"
            )
        if capability not in self._advertised:
            advertised = ", ".join(sorted(self._advertised)) or "nothing: call start() first"
            return (
                f"step {sid} uses {capability}, which is not advertised for {self._robot_id} (advertised: "
                f"{advertised})"
            )
        implementation = self._advertised[capability].implementation or {}
        problem = _external_step_problem(implementation, inputs)
        if problem is None:
            published = _published_by(capability, implementation, inputs)
            problem = None if published is None else self._allowlist_problem(*published)
        return None if problem is None else f"step {sid} ({capability}): {problem}"


class PeerSensing(AgenticRos):
    """A11: a read-only session to another car's AgenticROS server, for the body that names one of that car's sensors
    as a verification source (body schema verification_sources). It calls only PEER_TOOLS (snapshot() and read());
    every other method raises ValueError before the server, its publish and service allowlists are empty, and each
    call-log line also holds peer_for, the body the read is for.

    The server must not publish on its own either. Synapse publishes a zero Twist on the cmd_vel binding of every robot
    with a mobile base when its rosbridge drops, when it reconnects and when the server shuts down
    (core/src/safety.ts:321-380, transport-pool.ts:105-115 and :155-170), and a robot has a mobile base when its
    profile.features hold "base", or when it has no profile (safety.ts:267-273). So start() reads the config before
    the server is spawned and refuses any but peer_config_problem()'s: exactly this robot, sensor features only, the
    capability allowlist PEER_CAPABILITIES, every cmd_vel fallback on the guard input. Identity comes from that config:
    ros2_list_robots is not a peer tool."""

    _tools = PEER_TOOLS

    def __init__(self, robot_id, server, *, peer_for, log_path, timeouts=Timeouts()):
        _check_session(robot_id, server, timeouts)
        if not isinstance(peer_for, str) or not _ROBOT_ID.fullmatch(peer_for):
            raise ValueError(f"peer_for must be the id of the body the reads are for, not {_short(peer_for)}")
        if peer_for == robot_id:
            raise ValueError(f"{robot_id} cannot be its own peer: a body reads its own sensors through AgenticRos")
        empty = MappingProxyType({})
        self._setup(robot_id, server, log_path, timeouts, empty, empty, GUARD_DIRECT_TOPIC)
        self._peer_for = peer_for

    @property
    def peer_for(self):
        return self._peer_for

    def _log_extra(self):
        return {"peer_for": self._peer_for}

    def _preflight(self):
        super()._preflight()
        path = self._spec.config_path
        try:
            problem = peer_config_problem(json.loads(path.read_text(encoding="utf-8")), self._robot_id)
        except (OSError, ValueError) as exc:  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
            problem = f"it is no JSON config ({type(exc).__name__}: {_short_text(str(exc), 120)})"
        if problem is not None:
            raise _cannot_start(f"peer session of {self._robot_id} for {self._peer_for}: {path}: {problem}")

    async def _checked_server(self, server):
        """No capabilities: a peer server is checked by its config (_preflight) and its two read tools."""
        await server.session.initialize()
        offered = {tool.name for tool in (await server.session.list_tools()).tools}
        missing = sorted(PEER_TOOLS - offered)
        if missing:
            raise _cannot_start(f"the peer server offers no {', '.join(missing)}: is it AgenticROS at the pinned "
                                "version?")
        return MappingProxyType({})


def peer_config_problem(config, robot_id):
    """Why a Synapse config is not a safe peer config of robot_id (see PeerSensing), or None."""
    robots = config.get("robots") if isinstance(config, dict) else None
    if not isinstance(robots, list) or len(robots) != 1 or not isinstance(robots[0], dict):
        return f"robots must hold exactly one robot ({robot_id}), got {_short(robots)}"
    robot = robots[0]
    if robot.get("id") != robot_id:
        return f"the config's robot is {_short(robot.get('id'))}, not {robot_id}"
    if robot.get("namespace") not in ("", None):
        return f"robot {robot_id} has namespace {_short(robot.get('namespace'))}: it must be empty"
    if not isinstance(robot.get("profile"), dict):
        return (f"robot {robot_id} has no profile: Synapse then counts it as a mobile base "
                "(core/src/safety.ts:267-273) and publishes a zero Twist for it on its own")
    features = robot["profile"].get("features")
    if not isinstance(features, list):
        return f"profile.features must be a list of sensor features, got {_short(features)}"
    if "base" in features:
        return (f"robot {robot_id} has the feature base: Synapse would publish a zero Twist on its cmd_vel binding on "
                "its own (rosbridge drop, reconnect, shutdown: core/src/safety.ts:321-380); a peer config lists "
                "sensors only")
    others = sorted(set(features) - {"camera", "lidar"}, key=str)
    if others:
        return f"profile.features must be sensor features (camera, lidar) only, got {_short(others)}"
    binding = _nested(robot, "profile", "bindings", "cmd_vel")
    if binding != GUARD_DIRECT_TOPIC:
        return (f"profile.bindings.cmd_vel must be the guard input {GUARD_DIRECT_TOPIC} (unset, Synapse falls back to "
                f"the literal /cmd_vel: core/src/robot-profile.ts:202-205), got {_short(binding)}")
    fallback = _nested(config, "teleop", "cmdVelTopic")
    if fallback != GUARD_DIRECT_TOPIC:
        return f"teleop.cmdVelTopic must be the guard input {GUARD_DIRECT_TOPIC}, got {_short(fallback)}"
    if robot.get("capabilities") != list(PEER_CAPABILITIES):
        return (f"capabilities must be exactly {list(PEER_CAPABILITIES)} (the allowlist), got "
                f"{_short(robot.get('capabilities'))}")
    return None


def _check_session(robot_id, server, timeouts):
    """ValueError unless the values every session takes are well formed."""
    if not isinstance(robot_id, str) or not _ROBOT_ID.fullmatch(robot_id):
        raise ValueError(
            f"robot_id must be an id like robot_a (lower-case letters, digits, _), not {_short(robot_id)}"
        )
    if not isinstance(server, ServerSpec):
        raise ValueError(f"server must be a ServerSpec (see server_spec()), not {_kind(server)}")
    if not isinstance(timeouts, Timeouts):
        raise ValueError(f"timeouts must be a Timeouts, not {_kind(timeouts)}")


# -------------------------------------------------------------------------------------------- the session


async def _open_session(process, home):
    """A _Server around a started process: the pumps between its stdio and a ClientSession, and its exit watcher."""
    stack = AsyncExitStack()
    read_send, read_recv = anyio.create_memory_object_stream(0)
    write_send, write_recv = anyio.create_memory_object_stream(0)
    stdout_done, ended = anyio.Event(), anyio.Event()
    tasks = await stack.enter_async_context(anyio.create_task_group())
    stack.callback(tasks.cancel_scope.cancel)
    tasks.start_soon(_pump_stdout, process, read_send, stdout_done)
    tasks.start_soon(_pump_stdin, process, write_recv)
    tasks.start_soon(_watch_exit, process, read_send, stdout_done, ended)
    session = await stack.enter_async_context(ClientSession(read_recv, write_send))
    return _Server(stack, process, session, stdout_done, ended, home)


async def _pump_stdout(process, read_send, stdout_done):
    """Server stdout to the session, one JSON-RPC message per line (as mcp/client/stdio/__init__.py:139-163). The
    end of the output closes the session's read stream, which fails every pending call with CONNECTION_CLOSED at once.
    A background task must never raise: it would cancel the task that called start()."""
    try:
        async with read_send:
            pending = ""
            async for chunk in TextReceiveStream(process.stdout, errors="replace"):
                lines = (pending + chunk).split("\n")
                pending = lines.pop()
                for line in lines:
                    if line.strip():
                        await read_send.send(_session_message(line))
    except _STREAM_ERRORS:
        return  # the session or the process streams are being closed by _stop()
    except Exception:
        _LOG.exception("reading the server's output failed: its session ends")
    finally:
        stdout_done.set()


def _session_message(line):
    """The message of one line, or its parse error, which the session hands to its message handler (as the SDK does)."""
    try:
        return SessionMessage(types.JSONRPCMessage.model_validate_json(line))
    except ValidationError as exc:
        return exc


async def _pump_stdin(process, write_recv):
    """Session to server stdin, one JSON line per message (as mcp/client/stdio/__init__.py:165-180)."""
    try:
        async with write_recv:
            async for message in write_recv:
                line = message.message.model_dump_json(by_alias=True, exclude_none=True) + "\n"
                await process.stdin.send(line.encode())
    except _STREAM_ERRORS:
        return  # the server's stdin is gone: its output ends too, and the session with it
    except Exception:
        _LOG.exception("writing to the server failed: its session ends")


async def _watch_exit(process, read_send, stdout_done, ended):
    """Marks the server's end as soon as its process exits, also when something it started keeps its stdout open:
    after at most _DRAIN_S for its last output, the session's read stream is closed (pending calls fail at once)."""
    try:
        await process.wait()
        with anyio.move_on_after(_DRAIN_S):
            await stdout_done.wait()
    except Exception:
        _LOG.exception("waiting for the server's exit failed: its session ends")
    finally:
        read_send.close()
        ended.set()


async def _terminate(process, grace_s):
    """End the server and what it started in its session: TERM to the group, KILL after grace_s; reap it."""
    for signum in (signal.SIGTERM, signal.SIGKILL):
        if process.returncode is not None:
            break
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            break
        with anyio.move_on_after(grace_s):
            await process.wait()
    with anyio.move_on_after(grace_s):
        await process.aclose()


# ------------------------------------------------------------------------------------- answers and errors


def _parsed(tool, parse, result):
    try:
        return parse(result)
    except AgenticRosError:
        raise
    except _BadAnswer as exc:
        raise AgenticRosError(SERVICE_UNAVAILABLE, tool, f"unusable answer: {exc}") from None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
        raise AgenticRosError(SERVICE_UNAVAILABLE, tool, f"unusable answer ({type(exc).__name__})") from None


def _text_of(result):
    return "\n".join(item.text for item in result.content if isinstance(item, types.TextContent))


def _json_doc(text, *, last=True):
    """The JSON object of an answer: its whole text, else its last (or first) line. tools.ts writes compact JSON, so a
    document is one line (JSON.stringify leaves U+2028 unescaped: split on newlines only)."""
    lines = [line for line in text.split("\n") if line.strip()]
    candidates = [text, lines[-1] if last else lines[0]] if lines else [text]
    for candidate in candidates:
        try:
            doc = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(doc, dict):
            return doc
    raise _BadAnswer("no JSON object in the answer")


def _tool_error(tool, result):
    """isError: COMMAND_EXPIRED when the server says a request timed out, SERVICE_UNAVAILABLE when its rosbridge is
    unreachable or for any other error."""
    text = _text_of(result)
    expired = _TIMEOUT_TEXT.search(text) and not _UNREACHABLE_TEXT.search(text)
    code = COMMAND_EXPIRED if expired else SERVICE_UNAVAILABLE
    return AgenticRosError(code, tool, _short_text(text, _LOG_MESSAGE_MAX) or "the server reported an error, no text")


def _expired_text(tool, timeout_s):
    if tool == "run_mission":
        return (
            f"no result within {timeout_s:g} s; the mission may still be running in the server (it ignores "
            "cancellation: index.ts:96): stop the car with estop()"
        )
    return (
        f"no answer within {timeout_s:g} s; the server may still carry the call out (it ignores cancellation: "
        "index.ts:96)"
    )


def _named_expired_text(message, mission_id, found):
    """COMMAND_EXPIRED of a named mission after the client's own mission_cancel of it."""
    head = message.split(";", 1)[0]
    if found:
        return (f"{head}; the client cancelled it in the server by its mission_id {_short(mission_id)}: stop the car "
                "with estop() all the same")
    return (f"{message}; mission_cancel by its mission_id {_short(mission_id)} did not find it (see the call log)")


def _parse_robots(result):
    robots = _json_doc(_text_of(result)).get("robots")
    if not isinstance(robots, list) or not all(isinstance(robot, dict) for robot in robots):
        raise _BadAnswer("no list of robots")
    return robots


def _parse_capabilities(result):
    entries = _json_doc(_text_of(result)).get("capabilities")
    if not isinstance(entries, list):
        raise _BadAnswer("no list of capabilities")
    parsed = [_capability(index, entry) for index, entry in enumerate(entries)]
    return tuple(capability for capability, installed in parsed if installed)


def _capability(index, entry):
    """(Capability, installed) of one listed entry; marketplace entries are not installed
    (core/src/discoverable-capabilities.ts:107-121, :152-159)."""
    if not isinstance(entry, dict) or not isinstance(entry.get("id"), str) or not entry["id"]:
        raise _BadAnswer(f"capability entry {index} has no string id")
    requires, implementation = entry.get("requires", []), entry.get("implementation")
    if not isinstance(requires, list) or not all(isinstance(item, str) for item in requires):
        raise _BadAnswer(f"capability {entry['id']} has a malformed requires")
    if implementation is not None and not isinstance(implementation, dict):
        raise _BadAnswer(f"capability {entry['id']} has a malformed implementation")
    kind = _nested(entry, "source", "kind")
    capability = Capability(
        id=entry["id"],
        verb=str(entry.get("verb", "")),
        description=str(entry.get("description", "")),
        requires=tuple(requires),
        interruptible=_bool_or_none(entry.get("interruptible")),
        blocks_base=_bool_or_none(entry.get("blocks_base")),
        source_kind=kind if isinstance(kind, str) else None,
        implementation=implementation,
    )
    return capability, entry.get("installed") is True and entry.get("discoverable") is not True


def _capabilities_problem(capabilities):
    ids = [capability.id for capability in capabilities]
    twice = sorted({cap_id for cap_id in ids if ids.count(cap_id) > 1})
    if twice:
        return (
            f"the server lists capability {', '.join(twice)} twice; a mission step would run the first one "
            "(tools.ts:980): remove the duplicate skill"
        )
    bypass = sorted(set(ids) & _BASE_BYPASS)
    if bypass:
        return (
            f"the server advertises {', '.join(bypass)}, which can drive the base around the cmd guard: remove it "
            "from the robot's capabilities in its config"
        )
    return None


def _parse_topics(result):
    doc = _json_doc(_text_of(result))
    topics = doc.get("topics")
    if not isinstance(topics, list) or not all(
        isinstance(topic, dict) and isinstance(topic.get("name"), str) and isinstance(topic.get("type"), str)
        for topic in topics
    ):
        raise _BadAnswer("no list of {name, type} topics")
    total = doc.get("total")
    return TopicList(
        topics=tuple(TopicInfo(topic["name"], topic["type"]) for topic in topics),
        total=total if _is_int(total) else len(topics),
        truncated=doc.get("truncated") is True,
    )


def _parse_read(result):
    doc = _json_doc(_text_of(result), last=False)
    topic = doc.get("topic")
    if not isinstance(topic, str) or "message" not in doc:
        raise _BadAnswer("no topic and message")
    if "originalSize" in doc or doc["message"] == _TRUNCATED:
        size = doc.get("originalSize")
        return ReadResult(topic=topic, message=None, truncated=True, original_size=size if _is_int(size) else None)
    return ReadResult(topic=topic, message=doc["message"], truncated=False, original_size=None)


def _parse_snapshot(result):
    text = _text_of(result)
    images = [item for item in result.content if isinstance(item, types.ImageContent)]
    if not images:
        raise AgenticRosError(
            SERVICE_UNAVAILABLE, "ros2_camera_snapshot", f"the answer has no image item: {_short_text(text, 200)}"
        )
    match = _SNAPSHOT_TEXT.search(text)
    if match is None:
        raise _BadAnswer("the snapshot text names no topic")
    try:
        data = base64.b64decode(images[0].data, validate=True)
    except ValueError:
        raise _BadAnswer("the image is not valid base64") from None
    width, height = (int(match[2]), int(match[3])) if match[2] else (None, None)
    return Snapshot(topic=match[1], width=width, height=height, mime_type=images[0].mimeType, data=data)


def _parse_publish(topic, result):
    doc = _json_doc(_text_of(result))
    if doc.get("success") is not True:
        raise _BadAnswer("the publish was not confirmed")
    if doc.get("topic") != topic:
        raise AgenticRosError(
            SERVICE_UNAVAILABLE, "ros2_publish",
            f"the server published on {_short(doc.get('topic'))}, not on {topic}: check the robot's namespace",
        )


def _parse_service(result):
    doc = _json_doc(_text_of(result))
    if not isinstance(doc.get("success"), bool):
        raise _BadAnswer("no success flag")
    return ServiceResult(success=doc["success"], response=doc.get("response"))


def _parse_mission(result):
    """(mission_id, MissionResult) of a structured result, whatever its status; an unstructured isError raises."""
    try:
        doc = _json_doc(_text_of(result))
        if not isinstance(doc.get("mission_id"), str) or not isinstance(doc.get("status"), str):
            raise _BadAnswer("no mission_id and status")
    except _BadAnswer:
        if result.isError:
            raise _tool_error("run_mission", result) from None
        raise
    steps = doc.get("steps")
    return doc["mission_id"], MissionResult(
        status=doc["status"],
        summary=str(doc.get("summary", "")),
        steps=tuple(steps) if isinstance(steps, list) else (),
        raw=MappingProxyType(doc),
    )


def _parse_named_mission(requested, result):
    """_parse_mission of a mission sent with mission_id requested: a result under another id is SERVICE_UNAVAILABLE
    (the id the caller holds would cancel nothing)."""
    mission_id, outcome = _parse_mission(result)
    if mission_id != requested:
        raise AgenticRosError(
            SERVICE_UNAVAILABLE, "run_mission",
            f"asked for mission_id {requested}, the server ran the mission as {_short(mission_id)}: it cannot be "
            "cancelled by its id while it runs (is AgenticROS HIVE agent patch v2 applied? agenticros/build.sh)",
        )
    return mission_id, outcome


def _takes_mission_id(tool):
    """Whether a run_mission tool's input schema has a top-level mission_id (patch v2)."""
    schema = tool.inputSchema if isinstance(tool.inputSchema, dict) else {}
    properties = schema.get("properties")
    return isinstance(properties, dict) and "mission_id" in properties


def _parse_cancel(result):
    doc = _json_doc(_text_of(result))
    found, already = doc.get("found"), doc.get("already_cancelled")
    if not isinstance(found, bool) or not isinstance(already, bool):
        raise _BadAnswer("no found and already_cancelled flags")
    return CancelResult(found=found, already_cancelled=already)


def _cannot_start(text):
    return AgenticRosError(SERVICE_UNAVAILABLE, None, f"cannot start the server: {text}")


def _log_error(exc):
    """'<CODE>: <message>' of a failed call for the call log."""
    if isinstance(exc, AgenticRosError):
        code, message = exc.code, exc.message
    elif isinstance(exc, PublishNotAllowed):
        code, message = "PUBLISH_NOT_ALLOWED", str(exc)
    elif isinstance(exc, MissionNotAllowed):
        code, message = "MISSION_NOT_ALLOWED", str(exc)
    elif isinstance(exc, ServiceNotAllowed):
        code, message = "SERVICE_NOT_ALLOWED", str(exc)
    elif isinstance(exc, _ToolNotAllowed):
        code, message = "TOOL_NOT_ALLOWED", str(exc)
    elif isinstance(exc, (ValueError, TypeError)):
        code, message = "INVALID_ARGUMENT", str(exc)
    elif isinstance(exc, anyio.get_cancelled_exc_class()):
        code, message = "CANCELLED", "the caller cancelled the call"
    else:
        code, message = SERVICE_UNAVAILABLE, type(exc).__name__
    return f"{code}: {_short_text(message, _LOG_MESSAGE_MAX)}"


def _append_line(path, text):
    """One write on an O_APPEND descriptor, so concurrent lines never interleave."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, text.encode("ascii"))
    finally:
        os.close(fd)


def _digest(arguments):
    """The first 12 hex characters of the sha256 of the canonical JSON of the arguments (sorted keys, no spaces)."""
    try:
        text = json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=repr)
    except (TypeError, ValueError, RecursionError):
        text = f"<unserialisable {_kind(arguments)}>"
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:12]


# ------------------------------------------------------------------------------------------- the checks


def _remove_home(home):
    """Remove a server's HOME once the server is gone."""
    try:
        shutil.rmtree(home)
    except OSError as exc:
        _LOG.warning("could not remove the server's HOME %s: %s", home, exc)


def _checked_service_allowlist(allowlist):
    """A read-only copy of a service allowlist {service name: service type}, or ValueError saying what to fix."""
    if not isinstance(allowlist, Mapping):
        raise ValueError(
            f"service_allowlist must be a mapping {{service name: service type}}, not a {_kind(allowlist)}"
        )
    for name, srv_type in allowlist.items():
        if not isinstance(name, str) or not _TOPIC.fullmatch(name):
            raise ValueError(f"service allowlist: {_short(name)} is not a plain absolute service name like /hive/ping")
        if not isinstance(srv_type, str) or not _SRV_TYPE.fullmatch(srv_type):
            raise ValueError(
                f"service allowlist: the service type of {name} must be like std_srvs/srv/Trigger, "
                f"not {_short(srv_type)}"
            )
    return MappingProxyType(dict(allowlist))


def _checked_allowlist(allowlist):
    """A read-only copy of a publish allowlist that names no cmd_vel topic, or ValueError saying what to fix."""
    if not isinstance(allowlist, Mapping):
        raise ValueError(f"publish_allowlist must be a mapping {{topic: message type}}, not a {_kind(allowlist)}")
    for topic, msg_type in allowlist.items():
        _check_allowlist_entry(topic, msg_type)
    return MappingProxyType(dict(allowlist))


def _check_allowlist_entry(topic, msg_type):
    problem = _topic_key_problem(topic)
    if problem is not None:
        raise ValueError(f"publish allowlist: {problem}")
    if not isinstance(msg_type, str) or not _MSG_TYPE.fullmatch(msg_type):
        raise ValueError(
            f"publish allowlist: the message type of {topic} must be a ROS message type like std_msgs/msg/Bool, "
            f"not {_short(msg_type)}"
        )


def _topic_key_problem(topic):
    """Why topic cannot be an allowlist key; None when it can."""
    if not isinstance(topic, str) or not _TOPIC.fullmatch(topic):
        return (
            f"{_short(topic)} is not a plain absolute topic name like /hive/cmd_vel_in (letters, digits and _ between "
            "single slashes)"
        )
    if topic.rsplit("/", 1)[1].lower() == "cmd_vel":
        return f"{topic} is a car command topic (its last segment is cmd_vel): only the cmd guard publishes there"
    return None


def _steps_shape_problem(steps):
    if not isinstance(steps, list):
        return (
            f"steps must be a list of steps {{id, capability, inputs?, on_fail?, retry?}}, not a {_kind(steps)} "
            "(the natural-language goal form is not supported)"
        )
    if not steps:
        return "a mission needs at least one step"
    seen = set()
    for index, step in enumerate(steps):
        problem = _step_shape_problem(index, step, seen)
        if problem is not None:
            return problem
        seen.add(step["id"])
    return None


def _step_shape_problem(index, step, seen):
    if not isinstance(step, dict):
        return f"step {index} must be a mapping {{id, capability, ...}}, not a {_kind(step)}"
    unknown = sorted(set(step) - _STEP_KEYS)
    if unknown:
        return f"step {index} has unknown key(s) {', '.join(unknown)}: a step has {', '.join(sorted(_STEP_KEYS))}"
    sid = step.get("id")
    if not isinstance(sid, str) or not sid:
        return f"step {index} needs an id (a non-empty string)"
    if sid in seen:
        return f"duplicate step id {sid}: step ids must be unique"
    if not isinstance(step.get("capability"), str) or not step["capability"]:
        return f"step {sid} needs a capability (a non-empty string)"
    if not isinstance(step.get("inputs", {}), dict):
        return f"step {sid} inputs must be a mapping"
    if step.get("on_fail", "stop") not in ("stop", "continue"):
        return f"step {sid} on_fail must be stop or continue, not {_short(step['on_fail'])}"
    return _retry_problem(sid, step.get("retry"))


def _retry_problem(sid, retry):
    if retry is None:
        return None
    if not isinstance(retry, dict) or set(retry) - _RETRY_KEYS:
        return f"step {sid} retry must be a mapping of {', '.join(sorted(_RETRY_KEYS))}"
    attempts = retry.get("max_attempts")
    if not _is_int(attempts) or attempts < 1:
        return f"step {sid} retry.max_attempts must be an int >= 1, not {_short(attempts)}"
    for key in ("backoff_ms", "backoff_multiplier"):
        if key in retry and not (_is_finite_number(retry[key]) and retry[key] >= 0):
            return f"step {sid} retry.{key} must be a finite number >= 0, not {_short(retry[key])}"
    return None


def _external_step_problem(implementation, inputs):
    """Why a step of an external_ros_node capability is refused; None when it is not one or is a publish on the
    manifest topic. Synapse publishes on inputs.topic when it is given, and for any string mode but subscribe /
    subscribe_once (core/src/external-capability.ts:269-281): such a step must publish on its manifest topic or not
    exist (finding 5.5)."""
    if implementation.get("kind") != "external_ros_node":
        return None
    if "topic" in inputs:
        return "inputs.topic is refused: an external_ros_node step publishes on its manifest topic only"
    if implementation.get("action"):
        if set(inputs) != {"goal"}:
            return ("inputs must be exactly {goal: <the complete action goal>}: Synapse would otherwise build a goal "
                    "from x / y / yaw with 0 for what is missing (core/src/external-capability.ts:54-86)")
        if not isinstance(inputs["goal"], dict) or not inputs["goal"]:
            return f"inputs.goal must be a non-empty mapping (the action goal), not {_short(inputs['goal'])}"
        return None
    if implementation.get("service"):
        if set(inputs) != {"request"}:
            return "inputs must be exactly {request: <the service request>} (core/src/external-capability.ts:242)"
        if not isinstance(inputs["request"], dict):
            return f"inputs.request must be a mapping (the service request), not {_short(inputs['request'])}"
        return None
    if implementation.get("topic") and inputs.get("mode") != "publish":
        return f'inputs.mode must be "publish", not {_short(inputs.get("mode"))}: it must publish on its manifest topic'
    return None


def _published_by(capability, implementation, inputs):
    """The (topic, type) a step publishes on as Synapse dispatches it, None when it publishes nothing. The builtin
    publish_topic wins by id (core/src/mission-bindings.ts:72-79, :191); an external_ros_node capability publishes on
    its manifest topic unless it has an action or a service (mission-bindings.ts:153-154,
    core/src/external-capability.ts:181, :242, :269); any other id X runs tool ros2_X with the inputs as its arguments
    (mission-bindings.ts:147-162), so X = publish is ros2_publish."""
    if capability == "publish_topic":
        msg_type = inputs.get("type")
        return inputs.get("topic"), inputs.get("msg_type") if msg_type is None else msg_type
    if implementation.get("kind") == "external_ros_node":
        silent = implementation.get("action") or implementation.get("service") or not implementation.get("topic")
        return None if silent else (implementation["topic"], implementation.get("msg_type"))
    if capability == "publish":
        return inputs.get("topic"), inputs.get("type")
    return None


def _json_value(name, value):
    """value as it will be sent (a JSON round trip: plain dicts, lists, strings, numbers), or ValueError."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            f"{name} must be JSON data: no NaN or infinity, no bytes or other objects ({type(exc).__name__})"
        ) from None


def _require_ms(name, value):
    if not _is_int(value) or value < 1:
        raise ValueError(f"{name} must be a whole number of milliseconds >= 1, not {_short(value)}")


def _require_name(name, value, pattern, example):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise ValueError(f"{name} must be a name like {example}, not {_short(value)}")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _bool_or_none(value):
    return value if isinstance(value, bool) else None


def _nested(doc, *keys):
    for key in keys:
        if not isinstance(doc, dict):
            return None
        doc = doc.get(key)
    return doc


def _signal_name(number):
    try:
        return signal.Signals(number).name
    except ValueError:
        return str(number)


def _short_text(text, limit):
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _fixed(timeout_s):
    """prepare() of a call whose arguments this module builds itself: sent as they are, under timeout_s."""
    return lambda raw: (raw, timeout_s)
