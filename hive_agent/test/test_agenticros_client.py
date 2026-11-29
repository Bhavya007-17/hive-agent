"""Tests for hive_agent.act.agenticros against the FAKE AgenticROS server (fake_agenticros_server.py).

Gates first: every refusal (publish allowlist, mission step, start check, malformed value) is shown on a deliberately
bad case; for the refusals that must happen before the server, the fake's own record of every tools/call shows that
nothing reached it. Then the happy paths with their exact MCP arguments, the error mapping, the call log and the
server's lifetime. Neutral robot id robot_a; no ROS, no network, no TCP port.
"""
import base64
import hashlib
import json
import math
import os
import re
import signal
import site
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import anyio
import pytest

import fake_agenticros_server as fake
from hive_agent.act import agenticros as ar
from hive_car_stack import guard_core

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAKE_SERVER = HERE / "fake_agenticros_server.py"
ROBOT = "robot_a"
GRIPPER_TOPIC, GRIPPER_TYPE = "/gripper_open", "std_msgs/msg/Bool"
TWIST = {"linear": {"x": 0.0, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}}
TESTING = ar.Timeouts(
    start=20.0, capabilities=5.0, topics=5.0, read=2.0, snapshot=2.0, publish=5.0, estop=5.0, service=5.0,
    mission=10.0, cancel=5.0, stop=3.0,
)
LOG_KEYS = {"ts", "robot_id", "tool", "args_digest", "ms", "ok", "error"}
START_TOOLS = ["ros2_list_robots", "ros2_list_capabilities"]


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ------------------------------------------------------------------------------------ helpers


def make_spec(tmp_path, scenario=None, command=None):
    """The FAKE server's spec with a minimal complete environment: start() gives the server a fresh HOME, so the
    FAKE's Python finds the user site (anyio) through PYTHONUSERBASE."""
    config = tmp_path / "config.json"
    config.write_text("{}\n")
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps({"record": str(tmp_path / "calls.jsonl"), **(scenario or {})}))
    env = {
        "PATH": "/usr/bin:/bin", "SYNAPSE_CONFIG_PATH": str(config), "PYTHONUSERBASE": site.getuserbase(),
        fake.SCENARIO_ENV: str(scenario_path),
    }
    command = command or (sys.executable, str(FAKE_SERVER))
    return ar.ServerSpec(command=command, config_path=config, cwd=tmp_path, env=env)


def make_client(tmp_path, scenario=None, *, allowlist=None, services=None, timeouts=TESTING, spec=None):
    allowlist = ar.publish_allowlist_for(GRIPPER_TOPIC, GRIPPER_TYPE) if allowlist is None else allowlist
    extra = {} if services is None else {"service_allowlist": services}
    return ar.AgenticRos(
        ROBOT,
        spec or make_spec(tmp_path, scenario),
        log_path=tmp_path / "logs" / "calls.jsonl",
        publish_allowlist=allowlist,
        timeouts=timeouts,
        **extra,
    )


def recorded(tmp_path, tool=None):
    """The tools/calls the fake received, in order."""
    path = tmp_path / "calls.jsonl"
    calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [c for c in calls if tool is None or c["tool"] == tool]


def log_lines(tmp_path):
    return [json.loads(line) for line in (tmp_path / "logs" / "calls.jsonl").read_text().splitlines()]


def gone(pid):
    """True when the process no longer runs (absent, or a zombie waiting to be reaped)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return True
    return state in ("Z", "X")


def server_pids(tmp_path):
    """Live processes started with this test's scenario file in their environment."""
    marker = f"{fake.SCENARIO_ENV}={tmp_path / 'scenario.json'}".encode()
    pids = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            environ = (entry / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if marker in environ and not gone(int(entry.name)):
            pids.append(int(entry.name))
    return pids


def wait_until(predicate, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


async def await_until(predicate, timeout_s):
    with anyio.move_on_after(timeout_s):
        while not predicate():
            await anyio.sleep(0.02)
    return bool(predicate())


def step(capability, inputs=None, sid="s1", **extra):
    out = {"id": sid, "capability": capability, **extra}
    return out if inputs is None else {**out, "inputs": inputs}


def assert_code(info, code, *fragments):
    assert info.value.code == code, str(info.value)
    for fragment in fragments:
        assert fragment in str(info.value), str(info.value)


# ------------------------------------------------- the allowlist and other values, before any server


CAR_COMMAND_TOPICS = ["/cmd_vel", "/hive/cmd_vel", "/hive/CMD_VEL", "/a/b/Cmd_Vel"]


@pytest.mark.parametrize("topic", CAR_COMMAND_TOPICS)
def test_an_allowlist_naming_a_car_command_topic_is_refused(tmp_path, topic):
    allowlist = {**ar.publish_allowlist_for(None, None), topic: ar.GUARD_DIRECT_TYPE}
    with pytest.raises(ValueError, match="cmd_vel"):
        make_client(tmp_path, allowlist=allowlist)


MALFORMED_ALLOWLISTS = [
    pytest.param({"hive/cmd_vel_in": ar.GUARD_DIRECT_TYPE}, "absolute", id="relative_topic"),
    pytest.param({"/hive/cmd_vel_in/": ar.GUARD_DIRECT_TYPE}, "absolute", id="trailing_slash"),
    pytest.param({"//hive/cmd_vel_in": ar.GUARD_DIRECT_TYPE}, "absolute", id="double_slash"),
    pytest.param({" /hive/cmd_vel_in": ar.GUARD_DIRECT_TYPE}, "absolute", id="leading_space"),
    pytest.param({"/hive/cmd vel": ar.GUARD_DIRECT_TYPE}, "absolute", id="space_inside"),
    pytest.param({5: ar.GUARD_DIRECT_TYPE}, "absolute", id="topic_not_str"),
    pytest.param({"/hive/cmd_vel_in": "Twist"}, "message type", id="type_without_package"),
    pytest.param({"/hive/cmd_vel_in": None}, "message type", id="type_null"),
    pytest.param({"/hive/cmd_vel_in": "geometry_msgs/srv/Twist"}, "message type", id="service_type"),
    pytest.param(["/hive/cmd_vel_in"], "mapping", id="not_a_mapping"),
]


@pytest.mark.parametrize("allowlist, expect", MALFORMED_ALLOWLISTS)
def test_a_malformed_allowlist_is_refused(tmp_path, allowlist, expect):
    with pytest.raises(ValueError, match=expect):
        make_client(tmp_path, allowlist=allowlist)


@pytest.mark.parametrize("binding", ["/cmd_vel", "/hive/cmd_vel", "hive/cmd_vel_in", "", None])
def test_the_cmd_vel_binding_must_be_a_guard_input(tmp_path, binding):
    with pytest.raises(ValueError, match="cmd_vel_binding"):
        ar.AgenticRos(ROBOT, make_spec(tmp_path), log_path=tmp_path / "l.jsonl",
                      publish_allowlist=ar.publish_allowlist_for(None, None), cmd_vel_binding=binding)


@pytest.mark.parametrize("robot_id", ["Robot-A", "", "robot a", None, "1robot"])
def test_the_robot_id_is_checked(tmp_path, robot_id):
    with pytest.raises(ValueError, match="robot_id"):
        ar.AgenticRos(robot_id, make_spec(tmp_path), log_path=tmp_path / "l.jsonl",
                      publish_allowlist=ar.publish_allowlist_for(None, None))


@pytest.mark.parametrize("field, value", [
    ("publish", 0), ("read", -1.0), ("mission", math.inf), ("start", math.nan), ("stop", True), ("cancel", "5"),
])
def test_timeouts_must_be_positive_finite_numbers(field, value):
    with pytest.raises(ValueError, match=field):
        ar.Timeouts(**{field: value})


def test_a_server_spec_must_name_its_config_in_its_environment(tmp_path):
    spec = make_spec(tmp_path)
    with pytest.raises(ValueError, match="SYNAPSE_CONFIG_PATH"):
        replace(spec, config_path=tmp_path / "other.json")
    with pytest.raises(ValueError, match="SYNAPSE_CONFIG_PATH"):
        replace(spec, env={k: v for k, v in spec.env.items() if k != "SYNAPSE_CONFIG_PATH"})
    with pytest.raises(ValueError, match="command"):
        replace(spec, command=(sys.executable,))
    with pytest.raises(ValueError, match="absolute"):
        replace(spec, command=("python3", str(FAKE_SERVER)))
    with pytest.raises(ValueError, match="env"):
        replace(spec, env={**spec.env, "BAD": 5})
    for name in ("HOME", "SYNAPSE_SKILLS_CACHE"):
        with pytest.raises(ValueError, match=name):
            replace(spec, env={**spec.env, name: "/home/u"})


def test_server_spec_builds_the_complete_environment_from_one_constant_and_inherits_nothing(tmp_path):
    bin_dir = tmp_path / "nvm" / "bin"
    bin_dir.mkdir(parents=True)
    node = bin_dir / "node"
    node.write_text("#!/bin/sh\n")
    node.chmod(0o755)
    environ = {
        "PATH": f"/nowhere:{bin_dir}:/usr/bin", "HOME": "/home/u", "LANG": "C.UTF-8", "LC_ALL": "C", "USER": "u",
        "NODE_OPTIONS": "--require /tmp/planted.js", "NVM_DIR": "/home/u/.nvm", "NVM_BIN": str(bin_dir),
        "HTTPS_PROXY": "http://proxy:3128", "NO_PROXY": "*", "API_KEY": "never-passed",
        "SYNAPSE_ROBOT_NAMESPACE": "ns", "SYNAPSE_SKILL_GRANT": "all", "SYNAPSE_FLEET_PATH": "/home/u/fleet.json",
        "SYNAPSE_SKILLS_CACHE": "/home/u/cache", "OPENCLAW_CONFIG": "/home/u/.openclaw/openclaw.json",
    }
    spec = ar.server_spec(tmp_path / "index.js", tmp_path / "car.json", tmp_path, environ)
    assert spec.command == (str(node), str(tmp_path / "index.js"))
    assert (spec.config_path, spec.cwd) == (tmp_path / "car.json", tmp_path)
    assert dict(spec.env) == {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "SYNAPSE_CONFIG_PATH": str(tmp_path / "car.json"),
        "SYNAPSE_FLEET_PATH": "/dev/null/no-fleet.json",
        "SYNAPSE_SKILLS_API": "no-marketplace",
        "OPENCLAW_CONFIG": "/dev/null/no-openclaw.json",
    }
    with pytest.raises(TypeError):
        spec.env["PATH"] = "/tmp"


def test_server_spec_needs_node_on_the_given_path(tmp_path):
    with pytest.raises(ValueError, match="node"):
        ar.server_spec(tmp_path / "index.js", tmp_path / "car.json", tmp_path, {"PATH": str(tmp_path)})


@pytest.mark.parametrize("which", ["server_js", "config_path", "repo_root"])
def test_server_spec_refuses_relative_paths(tmp_path, which):
    paths = {"server_js": tmp_path / "index.js", "config_path": tmp_path / "car.json", "repo_root": tmp_path}
    paths[which] = Path("relative")
    with pytest.raises(ValueError, match=which):
        ar.server_spec(paths["server_js"], paths["config_path"], paths["repo_root"], {"PATH": "/usr/bin"})


def test_publish_allowlist_for_names_the_guard_inputs_and_the_gripper():
    guard = {ar.GUARD_TIMED_TOPIC: ar.GUARD_TIMED_TYPE, ar.GUARD_DIRECT_TOPIC: ar.GUARD_DIRECT_TYPE}
    assert ar.publish_allowlist_for(None, None) == guard
    assert ar.publish_allowlist_for(GRIPPER_TOPIC, GRIPPER_TYPE) == {**guard, GRIPPER_TOPIC: GRIPPER_TYPE}
    assert (ar.GUARD_TIMED_TOPIC, ar.GUARD_DIRECT_TOPIC) == (guard_core.TIMED_TOPIC, guard_core.DIRECT_TOPIC)


@pytest.mark.parametrize("topic, mtype, expect", [
    (GRIPPER_TOPIC, None, "both or neither"),
    (None, GRIPPER_TYPE, "both or neither"),
    (ar.GUARD_DIRECT_TOPIC, "std_msgs/msg/Bool", "guard"),
    ("/gripper/cmd_vel", GRIPPER_TYPE, "cmd_vel"),
    ("gripper_open", GRIPPER_TYPE, "absolute"),
])
def test_publish_allowlist_for_refuses_a_bad_gripper(topic, mtype, expect):
    with pytest.raises(ValueError, match=expect):
        ar.publish_allowlist_for(topic, mtype)


# ------------------------------------------- the cmd guard's timed-move payload and its seq (no server)


REFUSED_TIMED = [
    pytest.param(True, 0.0, 1.0, 1, "v", id="v_bool"),
    pytest.param("0.1", 0.0, 1.0, 1, "v", id="v_str"),
    pytest.param(math.nan, 0.0, 1.0, 1, "v", id="v_nan"),
    pytest.param(math.inf, 0.0, 1.0, 1, "v", id="v_inf"),
    pytest.param(10**400, 0.0, 1.0, 1, "v", id="v_overflows_float"),
    pytest.param(0.1, None, 1.0, 1, "w", id="w_null"),
    pytest.param(0.1, -math.inf, 1.0, 1, "w", id="w_inf"),
    pytest.param(0.1, 0.0, 0, 1, "duration_s", id="duration_zero"),
    pytest.param(0.1, 0.0, -1.0, 1, "duration_s", id="duration_negative"),
    pytest.param(0.1, 0.0, 3.0001, 1, "duration_s", id="duration_above_3"),
    pytest.param(0.1, 0.0, math.nan, 1, "duration_s", id="duration_nan"),
    pytest.param(0.1, 0.0, True, 1, "duration_s", id="duration_bool"),
    pytest.param(0.1, 0.0, 1.0, 0, "seq", id="seq_zero"),
    pytest.param(0.1, 0.0, 1.0, -5, "seq", id="seq_negative"),
    pytest.param(0.1, 0.0, 1.0, 1.0, "seq", id="seq_float"),
    pytest.param(0.1, 0.0, 1.0, True, "seq", id="seq_bool"),
    pytest.param(0.1, 0.0, 1.0, "3", "seq", id="seq_str"),
]

G2 = {
    "schema": "hive.guard-params.v1", "robot_id": ROBOT, "cmd_vel_topic": "/cmd_vel", "v_max_mps": 0.30,
    "w_max_radps": 2.0, "wheel_base_m": 0.2032, "wheel_start_mps": None,
}


def guard_accepts(text, now=100.0):
    params = guard_core.params_from_dict(G2)
    state = guard_core.on_timed(guard_core.initial_state(params), params, text, now)
    return state


@pytest.mark.parametrize("v, w, duration_s, seq, field", REFUSED_TIMED)
def test_timed_move_message_refuses_what_the_guard_refuses(v, w, duration_s, seq, field):
    with pytest.raises(ValueError, match=field):
        ar.timed_move_message(v, w, duration_s, seq)
    text = json.dumps({"v": v, "w": w, "duration_s": duration_s, "seq": seq}, default=str)
    assert guard_accepts(text).last_cmd.accepted is False


@pytest.mark.parametrize("v, w, duration_s, seq", [(0.2, -0.5, 1.5, 7), (0, 0, 3.0, 1), (-0.3, 2, 0.001, 10**13)])
def test_timed_move_message_round_trips_through_the_guard_parser(v, w, duration_s, seq):
    message = ar.timed_move_message(v, w, duration_s, seq)
    assert set(message) == {"data"}
    assert json.loads(message["data"]) == {"v": v, "w": w, "duration_s": duration_s, "seq": seq}
    state = guard_accepts(message["data"])
    assert state.last_cmd.accepted is True
    assert (state.last_seq, state.last_cmd.v_req, state.last_cmd.w_req) == (seq, v, w)


def test_the_timed_limit_is_the_guards():
    assert ar.GUARD_TIMED_MAX_S == guard_core.GuardParams.__dataclass_fields__["timed_max_s"].default


def test_seq_source_starts_at_the_wall_clock_and_strictly_increases():
    ticks = iter([1000, 1000, 1000, 1005, 990, 990])
    seqs = ar.SeqSource(clock_ms=lambda: next(ticks))
    assert [seqs.next() for _ in range(6)] == [1000, 1001, 1002, 1005, 1006, 1007]


def test_seq_source_of_a_later_client_starts_above_an_earlier_one():
    earlier = ar.SeqSource(clock_ms=lambda: 5000)
    sent = [earlier.next() for _ in range(3)]
    assert ar.SeqSource(clock_ms=lambda: 5003).next() > max(sent)


def test_seq_source_default_clock_is_wall_milliseconds():
    before = time.time_ns() // 1_000_000
    value = ar.SeqSource().next()
    assert before <= value <= time.time_ns() // 1_000_000


@pytest.mark.parametrize("bad", [1000.5, True, None, "1000", 0, -3])
def test_seq_source_refuses_a_clock_that_is_not_positive_int_milliseconds(bad):
    with pytest.raises(ValueError, match="clock_ms"):
        ar.SeqSource(clock_ms=lambda: bad).next()


# ------------------------------------------------------------------- start: refusals, then success


START_REFUSED = [
    pytest.param({"robots": [fake.default_robot(cmd_vel="/cmd_vel")]}, "cmd_vel", id="binding_is_car_cmd_vel"),
    pytest.param({"robots": [fake.default_robot(cmd_vel="/hive/cmd_vel_timed")]}, "cmd_vel", id="binding_other"),
    pytest.param({"robots": [{**fake.default_robot(), "profile": None}]}, "cmd_vel", id="no_profile"),
    pytest.param({"robots": [fake.default_robot(robot_id="robot_b")]}, "robot_b", id="other_robot"),
    pytest.param({"robots": [fake.default_robot(), fake.default_robot(robot_id="robot_b")]}, "exactly",
                 id="two_robots"),
    pytest.param({"robots": [fake.default_robot(namespace="ns")]}, "namespace", id="namespace"),
    pytest.param({"capabilities": [*fake.DEFAULT_CAPABILITIES, fake.builtin("drive_base", "drive", ["base"])]},
                 "drive_base", id="drive_base_advertised"),
    pytest.param({"capabilities": [*fake.DEFAULT_CAPABILITIES, fake.in_process("follow_me_start", "follow")]},
                 "follow_me_start", id="follow_me_advertised"),
    pytest.param({"capabilities": [*fake.DEFAULT_CAPABILITIES, fake.builtin("list_topics", "introspect")]},
                 "twice", id="duplicate_capability"),
    pytest.param({"capabilities": [{"verb": "x", "description": "FAKE no id", "source": {"kind": "skill"}}]},
                 "capabilit", id="malformed_capability"),
    pytest.param({"hide_tools": ["ros2_estop"]}, "ros2_estop", id="tool_missing"),
    pytest.param({"is_error": {"ros2_list_robots": "FAKE config broken"}}, "config broken", id="list_robots_error"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("scenario, expect", START_REFUSED)
async def test_start_refuses_a_server_that_is_not_this_cars_or_goes_around_the_guard(tmp_path, scenario, expect):
    client = make_client(tmp_path, scenario)
    with pytest.raises(ar.AgenticRosError) as info:
        await client.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, expect)
    assert client.pid is None
    assert await await_until(lambda: not server_pids(tmp_path), 5.0), "a refused server is still running"
    assert not recorded(tmp_path, "ros2_publish")


@pytest.mark.anyio
async def test_start_checks_with_tools_that_need_no_transport_and_keeps_the_server(tmp_path):
    async with make_client(tmp_path) as client:
        pid = client.pid
        assert pid is not None and not gone(pid)
        assert server_pids(tmp_path) == [pid]
    assert [c["tool"] for c in recorded(tmp_path)] == START_TOOLS
    assert recorded(tmp_path)[1]["arguments"] == {"robot_id": ROBOT}
    assert [line["tool"] for line in log_lines(tmp_path)] == START_TOOLS


@pytest.mark.anyio
async def test_marketplace_entries_never_block_start_and_are_dropped(tmp_path):
    caps = [*fake.DEFAULT_CAPABILITIES, fake.discoverable("drive_base", "drive"),
            {**fake.builtin("measure_depth", "measure"), "installed": False}]
    async with make_client(tmp_path, {"capabilities": caps}) as client:
        ids = [c.id for c in await client.capabilities()]
    assert ids == ["list_topics", "subscribe_once", "timed_move"]


@pytest.mark.anyio
async def test_a_missing_server_file_is_reported_before_spawning(tmp_path):
    spec = make_spec(tmp_path, command=(sys.executable, str(tmp_path / "build" / "index.js")))
    client = make_client(tmp_path, spec=spec)
    with pytest.raises(ar.AgenticRosError) as info:
        await client.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, str(tmp_path / "build" / "index.js"), "agenticros/build.sh")
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.anyio
async def test_a_missing_config_file_is_reported_before_spawning(tmp_path):
    spec = make_spec(tmp_path)
    missing = tmp_path / "configs" / "laptop" / "robot_a.json"
    spec = replace(spec, config_path=missing, env={**spec.env, "SYNAPSE_CONFIG_PATH": str(missing)})
    with pytest.raises(ar.AgenticRosError) as info:
        await make_client(tmp_path, spec=spec).start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, str(missing), "scripts/gen_agenticros_config.py")
    assert not (tmp_path / "calls.jsonl").exists()


@pytest.mark.anyio
async def test_a_program_that_is_not_an_executable_file_is_reported_before_spawning(tmp_path):
    missing = tmp_path / "nvm" / "bin" / "node"
    spec = make_spec(tmp_path, command=(str(missing), str(FAKE_SERVER)))
    with pytest.raises(ar.AgenticRosError) as info:
        await make_client(tmp_path, spec=spec).start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, str(missing), "executable")
    assert not (tmp_path / "calls.jsonl").exists()


def seen_home(seen_path, spec):
    """The fresh HOME the FAKE server got, after checking its whole environment (as execve delivered it) is exactly
    the spec's plus HOME and SYNAPSE_SKILLS_CACHE, and that HOME was an empty directory."""
    seen = json.loads(seen_path.read_text())
    home = Path(seen["env"]["HOME"])
    assert seen["env"] == {**spec.env, "HOME": str(home), "SYNAPSE_SKILLS_CACHE": str(home / "skills-cache")}
    assert seen["home_entries"] == [] and home.is_dir()
    return home


@pytest.mark.anyio
async def test_the_server_gets_exactly_its_environment_and_a_fresh_empty_home_per_start(tmp_path):
    seen_path = tmp_path / "server_env.json"
    spec = make_spec(tmp_path, {"record_env": str(seen_path)})
    async with make_client(tmp_path, spec=spec) as client:
        homes = [seen_home(seen_path, spec)]
        await client.start()
        homes.append(seen_home(seen_path, spec))
    assert homes[0] != homes[1]
    assert not any(home.exists() for home in homes), "a server HOME was left behind"


@pytest.mark.anyio
async def test_a_server_that_dies_at_once_is_reported_with_its_stderr_log(tmp_path):
    dies = tmp_path / "dies.py"
    dies.write_text("import sys\nsys.stderr.write('FAKE server dying on purpose\\n')\nsys.exit(7)\n")
    client = make_client(tmp_path, spec=make_spec(tmp_path, command=(sys.executable, str(dies))))
    with pytest.raises(ar.AgenticRosError) as info:
        await client.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, str(client.stderr_path))
    assert client.stderr_path.parent == tmp_path / "logs"
    assert "FAKE server dying on purpose" in client.stderr_path.read_text()


@pytest.mark.anyio
async def test_a_start_that_gets_no_answer_is_bounded_and_stops_the_server(tmp_path):
    client = make_client(tmp_path, {"hang": ["ros2_list_robots"]}, timeouts=replace(TESTING, start=1.5))
    started = time.monotonic()
    with pytest.raises(ar.AgenticRosError) as info:
        await client.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, "1.5")
    assert time.monotonic() - started < 1.5 + TESTING.stop + 2.0
    assert await await_until(lambda: not server_pids(tmp_path), 5.0)


# ------------------------------------------ publish: refused before anything reaches the server


REFUSED_PUBLISH = [
    pytest.param("/cmd_vel", ar.GUARD_DIRECT_TYPE, id="car_cmd_vel"),
    pytest.param("cmd_vel", ar.GUARD_DIRECT_TYPE, id="cmd_vel_relative"),
    pytest.param("/cmd_vel/", ar.GUARD_DIRECT_TYPE, id="cmd_vel_trailing_slash"),
    pytest.param("//cmd_vel", ar.GUARD_DIRECT_TYPE, id="cmd_vel_double_slash"),
    pytest.param("/robot_a/cmd_vel", ar.GUARD_DIRECT_TYPE, id="namespaced_cmd_vel"),
    pytest.param("/hive/CMD_VEL", ar.GUARD_DIRECT_TYPE, id="cmd_vel_upper_case"),
    pytest.param(" /hive/cmd_vel_in", ar.GUARD_DIRECT_TYPE, id="guard_topic_with_space"),
    pytest.param("/hive/cmd_vel_nav", ar.GUARD_DIRECT_TYPE, id="outside_allowlist_nav_input"),
    pytest.param("/other", "std_msgs/msg/String", id="outside_allowlist"),
    pytest.param(ar.GUARD_DIRECT_TOPIC, "std_msgs/msg/String", id="wrong_type"),
    pytest.param(ar.GUARD_TIMED_TOPIC, ar.GUARD_DIRECT_TYPE, id="wrong_type_timed"),
    pytest.param(GRIPPER_TOPIC, "std_msgs/msg/String", id="wrong_type_gripper"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("topic, mtype", REFUSED_PUBLISH)
async def test_a_publish_outside_the_allowlist_never_reaches_the_server(tmp_path, topic, mtype):
    async with make_client(tmp_path) as client:
        with pytest.raises(ar.PublishNotAllowed):
            await client.publish(topic, mtype, TWIST)
    assert not recorded(tmp_path, "ros2_publish")
    line = log_lines(tmp_path)[-1]
    assert (line["tool"], line["ok"]) == ("ros2_publish", False)
    assert line["error"].startswith("PUBLISH_NOT_ALLOWED: ")


FORBIDDEN_TOOLS = [
    "ros2_action_goal", "ros2_navigate_to_place", "ros2_param_set", "ros2_follow_me_start", "ros2_follow_me_stop",
    "ros2_find_object", "ros2_install_skill", "ros2_create_skill", "ros2_publish ", "ROS2_PUBLISH",
]


@pytest.mark.anyio
@pytest.mark.parametrize("tool", FORBIDDEN_TOOLS)
async def test_no_tool_outside_the_clients_set_reaches_the_server(tmp_path, tool):
    """There is no public way to name a tool; this drives the private call path the methods share."""
    async with make_client(tmp_path) as client:
        with pytest.raises(ValueError, match="not one this client calls"):
            await client._call(tool, {}, lambda raw: (raw, 1.0), lambda result: result)
    assert not recorded(tmp_path, tool)
    assert log_lines(tmp_path)[-1]["error"].startswith("TOOL_NOT_ALLOWED: ")


PING = {"/hive/ping": "std_srvs/srv/Trigger"}
REFUSED_SERVICES = [
    pytest.param("/hive/ping", "std_srvs/srv/Trigger", None, id="default_allowlist_is_empty"),
    pytest.param("/hive/other", "std_srvs/srv/Trigger", PING, id="outside_allowlist"),
    pytest.param("/hive/ping", "std_srvs/srv/SetBool", PING, id="wrong_type"),
    pytest.param(" /hive/ping", "std_srvs/srv/Trigger", PING, id="padded_name"),
    pytest.param(["/hive/ping"], "std_srvs/srv/Trigger", PING, id="name_not_str"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("name, srv_type, services", REFUSED_SERVICES)
async def test_a_service_outside_the_service_allowlist_never_reaches_the_server(tmp_path, name, srv_type, services):
    async with make_client(tmp_path, services=services) as client:
        with pytest.raises(ar.ServiceNotAllowed):
            await client.service(name, srv_type)
    assert not recorded(tmp_path, "ros2_service_call")
    assert log_lines(tmp_path)[-1]["error"].startswith("SERVICE_NOT_ALLOWED: ")


@pytest.mark.parametrize("services, expect", [
    ({"hive/ping": "std_srvs/srv/Trigger"}, "absolute"),
    ({"/hive/ping/": "std_srvs/srv/Trigger"}, "absolute"),
    ({"/hive/ping": "std_srvs/msg/Bool"}, "service type"),
    ({"/hive/ping": None}, "service type"),
    (["/hive/ping"], "mapping"),
])
def test_a_malformed_service_allowlist_is_refused(tmp_path, services, expect):
    with pytest.raises(ValueError, match=expect):
        make_client(tmp_path, services=services)


@pytest.mark.anyio
@pytest.mark.parametrize("message", [[1, 2], "data", {"linear": {"x": math.nan}}, {"data": b"raw"}])
async def test_a_publish_message_must_be_a_json_mapping(tmp_path, message):
    async with make_client(tmp_path) as client:
        with pytest.raises(ValueError, match="message"):
            await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, message)
    assert not recorded(tmp_path, "ros2_publish")
    assert log_lines(tmp_path)[-1]["error"].startswith("INVALID_ARGUMENT: ")


# --------------------------------------------------------- each method: happy path, exact arguments


@pytest.mark.anyio
async def test_publish_sends_exactly_topic_type_and_message(tmp_path):
    seqs = ar.SeqSource(clock_ms=lambda: 1234)
    timed = ar.timed_move_message(0.2, 0.0, 1.0, seqs.next())
    async with make_client(tmp_path) as client:
        assert await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, TWIST) is None
        await client.publish(ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE, timed)
        await client.publish(GRIPPER_TOPIC, GRIPPER_TYPE, {"data": True})
    assert [c["arguments"] for c in recorded(tmp_path, "ros2_publish")] == [
        {"topic": ar.GUARD_DIRECT_TOPIC, "type": ar.GUARD_DIRECT_TYPE, "message": TWIST},
        {"topic": ar.GUARD_TIMED_TOPIC, "type": ar.GUARD_TIMED_TYPE, "message": timed},
        {"topic": GRIPPER_TOPIC, "type": GRIPPER_TYPE, "message": {"data": True}},
    ]


@pytest.mark.anyio
async def test_a_publish_the_server_reports_on_another_topic_is_an_error(tmp_path):
    async with make_client(tmp_path, {"published_as": "/elsewhere"}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, TWIST)
    assert_code(info, ar.SERVICE_UNAVAILABLE, "/elsewhere")


@pytest.mark.anyio
async def test_capabilities_returns_the_installed_entries_with_their_fields(tmp_path):
    async with make_client(tmp_path) as client:
        caps = await client.capabilities()
    assert caps[2] == ar.Capability(
        id="timed_move", verb="move", description="FAKE skill timed_move", requires=("base",), interruptible=False,
        blocks_base=True, source_kind="skill",
        implementation={"kind": "external_ros_node", "topic": "/hive/cmd_vel_timed", "msg_type": "std_msgs/msg/String"},
    )
    first = caps[0]
    assert (first.id, first.requires, first.blocks_base, first.implementation) == ("list_topics", (), None, None)
    assert caps[0].source_kind == "builtin" and caps[0].interruptible is True
    assert recorded(tmp_path, "ros2_list_capabilities")[-1]["arguments"] == {"robot_id": ROBOT}


@pytest.mark.anyio
async def test_topics_lists_at_most_what_the_server_lists(tmp_path):
    topics = [{"name": f"/t{i}", "type": "std_msgs/msg/String"} for i in range(60)]
    async with make_client(tmp_path, {"topics": topics}) as client:
        listed = await client.topics()
    assert listed.total == 60 and listed.truncated is True
    assert listed.topics[:2] == (ar.TopicInfo("/t0", "std_msgs/msg/String"), ar.TopicInfo("/t1", "std_msgs/msg/String"))
    assert len(listed.topics) == 50
    assert recorded(tmp_path, "ros2_list_topics")[-1]["arguments"] == {}


@pytest.mark.anyio
async def test_read_returns_one_message_with_exact_arguments(tmp_path):
    async with make_client(tmp_path, {"reads": {"/scan": {"ranges": [1.0, 2.5]}}}) as client:
        result = await client.read("/scan", "sensor_msgs/msg/LaserScan", 500)
    assert result == ar.ReadResult(topic="/scan", message={"ranges": [1.0, 2.5]}, truncated=False, original_size=None)
    assert recorded(tmp_path, "ros2_subscribe_once")[-1]["arguments"] == {
        "topic": "/scan", "type": "sensor_msgs/msg/LaserScan", "timeout": 500,
    }


@pytest.mark.anyio
async def test_a_truncated_read_never_pretends_to_have_data(tmp_path):
    async with make_client(tmp_path, {"reads": {"/scan": {"ranges": [0.5] * 3000}}}) as client:
        result = await client.read("/scan", "sensor_msgs/msg/LaserScan", 500)
    assert (result.topic, result.message, result.truncated) == ("/scan", None, True)
    assert result.original_size > 8000


@pytest.mark.anyio
async def test_a_read_the_server_times_out_is_command_expired(tmp_path):
    async with make_client(tmp_path) as client:
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as info:
            await client.read("/silent", "std_msgs/msg/String", 200)
    assert_code(info, ar.COMMAND_EXPIRED, "Timeout waiting")
    assert time.monotonic() - started < 0.2 + TESTING.read


@pytest.mark.anyio
@pytest.mark.parametrize("topic, mtype, timeout_ms", [
    ("/scan", "sensor_msgs/msg/LaserScan", 0), ("/scan", "sensor_msgs/msg/LaserScan", True),
    ("/scan", "sensor_msgs/msg/LaserScan", 1.5), ("", "sensor_msgs/msg/LaserScan", 100), ("/scan", "", 100),
])
async def test_read_arguments_are_checked_before_sending(tmp_path, topic, mtype, timeout_ms):
    async with make_client(tmp_path) as client:
        with pytest.raises(ValueError):
            await client.read(topic, mtype, timeout_ms)
    assert not recorded(tmp_path, "ros2_subscribe_once")


IMAGE = bytes(range(256))


@pytest.mark.anyio
async def test_snapshot_returns_the_image_bytes(tmp_path):
    snap = {"topic": "/camera/image_raw", "width": 4, "height": 3, "mime_type": "image/png",
            "image_b64": base64.b64encode(IMAGE).decode()}
    async with make_client(tmp_path, {"snapshot": snap}) as client:
        result = await client.snapshot(timeout_ms=1500)
    assert result == ar.Snapshot(topic="/camera/image_raw", width=4, height=3, mime_type="image/png", data=IMAGE)
    assert recorded(tmp_path, "ros2_camera_snapshot")[-1]["arguments"] == {"timeout": 1500}


@pytest.mark.anyio
async def test_snapshot_without_a_size_carries_unknown_as_none(tmp_path):
    snap = {"topic": "/camera/image_raw", "image_b64": base64.b64encode(IMAGE).decode()}
    async with make_client(tmp_path, {"snapshot": snap}) as client:
        result = await client.snapshot()
    assert (result.width, result.height, result.data) == (None, None, IMAGE)
    assert recorded(tmp_path, "ros2_camera_snapshot")[-1]["arguments"] == {"timeout": 10000}


@pytest.mark.anyio
@pytest.mark.parametrize("image_b64", [None, "c2hvcnQ="])
async def test_snapshot_without_an_image_item_is_service_unavailable(tmp_path, image_b64):
    async with make_client(tmp_path, {"snapshot": {"topic": "/camera/image_raw", "image_b64": image_b64}}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.snapshot()
    assert_code(info, ar.SERVICE_UNAVAILABLE, "image")


@pytest.mark.anyio
async def test_estop_reports_the_guard_topic(tmp_path):
    async with make_client(tmp_path) as client:
        assert await client.estop() == ar.EstopResult(topic=ar.GUARD_DIRECT_TOPIC)
    assert recorded(tmp_path, "ros2_estop")[-1]["arguments"] == {}


@pytest.mark.anyio
@pytest.mark.parametrize("estop, expect", [
    ({"topic": "/cmd_vel"}, "/cmd_vel"), ({"skipped": "no_mobile_base"}, "skipped"),
])
async def test_an_estop_that_missed_the_guard_is_service_unavailable(tmp_path, estop, expect):
    async with make_client(tmp_path, {"estop": estop}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.estop()
    assert_code(info, ar.SERVICE_UNAVAILABLE, expect)


@pytest.mark.anyio
async def test_service_calls_with_exact_arguments(tmp_path):
    scenario = {"service": {"success": False, "response": {"message": "FAKE refused"}}}
    async with make_client(tmp_path, scenario, services=PING) as client:
        first = await client.service("/hive/ping", "std_srvs/srv/Trigger", {"a": 1})
        await client.service("/hive/ping", "std_srvs/srv/Trigger")
    assert first == ar.ServiceResult(success=False, response={"message": "FAKE refused"})
    assert [c["arguments"] for c in recorded(tmp_path, "ros2_service_call")] == [
        {"service": "/hive/ping", "type": "std_srvs/srv/Trigger", "args": {"a": 1}},
        {"service": "/hive/ping", "type": "std_srvs/srv/Trigger"},
    ]


@pytest.mark.anyio
async def test_cancel_with_exact_arguments(tmp_path):
    async with make_client(tmp_path, {"cancel": {"found": True, "already_cancelled": False}}) as client:
        assert await client.cancel("mn_1", reason="operator") == ar.CancelResult(found=True, already_cancelled=False)
        await client.cancel("mn_2")
        with pytest.raises(ValueError, match="mission_id"):
            await client.cancel("")
    assert [c["arguments"] for c in recorded(tmp_path, "mission_cancel")] == [
        {"mission_id": "mn_1", "reason": "operator"}, {"mission_id": "mn_2"},
    ]


# ---------------------------------------------------------------------------- missions: the step check


TIMED = fake.external("timed_move", "move", ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE)
GRIP = fake.external("gripper_set", "grip", GRIPPER_TOPIC, GRIPPER_TYPE, requires=("gripper",))
BEEP = fake.external("beep", "beep", "/beep", "std_msgs/msg/Empty", requires=())
BAD_TYPE = fake.external("bad_type", "move", ar.GUARD_DIRECT_TOPIC, "std_msgs/msg/Bool")
NAV = fake.external_action("nav_goal", "navigate", "navigate_to_pose", "nav2_msgs/action/NavigateToPose")
SAVE = fake.external_service("save_map", "save", "/slam_toolbox/save_map", "slam_toolbox/srv/SaveMap")
# An action and a topic in one manifest: Synapse dispatches the action (core/src/external-capability.ts:181, :269).
NAV_WITH_TOPIC = {**NAV, "id": "nav_topic",
                  "implementation": {**NAV["implementation"], "topic": "/beep", "msg_type": "std_msgs/msg/Empty"}}
MISSION_CAPS = [
    fake.builtin("list_topics", "introspect"), fake.builtin("subscribe_once", "read"),
    fake.builtin("publish_topic", "publish"), TIMED, GRIP, BEEP, BAD_TYPE, NAV, SAVE, NAV_WITH_TOPIC,
    fake.in_process("publish", "publish"), fake.in_process("wave", "wave"),
]
MOVE = {"mode": "publish", "message": ar.timed_move_message(0.2, 0.0, 1.0, 1)}
NAV_GOAL = {"pose": {"header": {"frame_id": "map"},
                     "pose": {"position": {"x": 1.0, "y": 2.0, "z": 0.0},
                              "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}}}}
SAVE_REQUEST = {"name": {"data": "/tmp/hive-map"}}

REFUSED_STEPS = [
    pytest.param([step("fly")], "not advertised", id="unknown_capability"),
    pytest.param([step("drive_base", {"linear_x": 0.2})], "around the cmd guard", id="drive_base"),
    pytest.param([step("find_object", {"target": "cup"})], "around the cmd guard", id="find_object"),
    pytest.param([step("follow_person")], "around the cmd guard", id="follow_person"),
    pytest.param([step("follow_me_stop")], "around the cmd guard", id="follow_me_stop"),
    pytest.param([step("timed_move", {**MOVE, "topic": "/cmd_vel"})], "inputs.topic", id="external_topic_cmd_vel"),
    pytest.param([step("timed_move", {**MOVE, "topic": ar.GUARD_TIMED_TOPIC})], "inputs.topic",
                 id="external_topic_even_its_own"),
    pytest.param([step("timed_move", {**MOVE, "topic": "  /hive/cmd_vel_timed "})], "inputs.topic",
                 id="external_topic_padded"),
    pytest.param([step("timed_move", {**MOVE, "topic": "{{s0.outputs.topic}}"})], "inputs.topic",
                 id="external_templated_topic"),
    pytest.param([step("timed_move", {**MOVE, "topic": None})], "inputs.topic", id="external_topic_null"),
    pytest.param([step("beep", {"topic": "/anything"})], "inputs.topic", id="external_read_with_topic"),
    pytest.param([step("timed_move", {**MOVE, "mode": "PUBLISH"})], "inputs.mode", id="external_mode_upper_case"),
    pytest.param([step("timed_move", {**MOVE, "mode": ""})], "inputs.mode", id="external_mode_empty"),
    pytest.param([step("timed_move", {"message": MOVE["message"]})], "inputs.mode", id="external_mode_missing"),
    pytest.param([step("beep", {"mode": "subscribe_once"})], "inputs.mode", id="external_subscribe_once"),
    pytest.param([step("beep", {"mode": "subscribe"})], "inputs.mode", id="external_subscribe"),
    pytest.param([step("timed_move", {"mode": 1})], "inputs.mode", id="external_mode_not_str"),
    pytest.param([step("beep", {"mode": "publish"})], "allowlist", id="external_manifest_topic_outside"),
    pytest.param([step("bad_type", {"mode": "publish"})], "takes", id="external_manifest_wrong_type"),
    pytest.param([step("timed_move", MOVE, sid="a"), step("timed_move", {**MOVE, "topic": "/cmd_vel"}, sid="b")],
                 "inputs.topic", id="allowed_step_before_a_refused_one"),
    pytest.param([step("publish_topic", {"topic": "/cmd_vel", "type": ar.GUARD_DIRECT_TYPE, "message": TWIST})],
                 "allowlist", id="publish_topic_cmd_vel"),
    pytest.param([step("publish_topic", {"topic": ar.GUARD_DIRECT_TOPIC, "type": "std_msgs/msg/String"})], "takes",
                 id="publish_topic_wrong_type"),
    pytest.param([step("publish_topic", {"topic": [ar.GUARD_DIRECT_TOPIC], "type": ar.GUARD_DIRECT_TYPE})],
                 "allowlist", id="publish_topic_list_topic"),
    pytest.param([step("publish_topic", {"topic": ar.GUARD_DIRECT_TOPIC})], "takes", id="publish_topic_no_type"),
    pytest.param([step("publish", {"topic": "/cmd_vel", "type": ar.GUARD_DIRECT_TYPE, "message": TWIST})],
                 "allowlist", id="skill_id_publish_route"),
    pytest.param([step("list_topics"), step("subscribe_once", {"topic": "/scan"})], "duplicate", id="duplicate_ids"),
    pytest.param([step("list_topics", sid="")], "id", id="empty_id"),
    pytest.param([{"capability": "list_topics"}], "id", id="missing_id"),
    pytest.param([step(5)], "capability", id="capability_not_str"),
    pytest.param([{"id": "s1", "capability": "list_topics", "inputs": [1]}], "inputs", id="inputs_not_mapping"),
    pytest.param([{"id": "s1", "capability": "list_topics", "input": {}}], "unknown key", id="unknown_key"),
    pytest.param([step("list_topics", on_fail="retry")], "on_fail", id="bad_on_fail"),
    pytest.param([step("list_topics", retry=3)], "retry", id="retry_not_mapping"),
    pytest.param([step("list_topics", retry={"max_attempts": 0})], "max_attempts", id="retry_zero_attempts"),
    pytest.param([step("list_topics", retry={"tries": 2})], "retry", id="retry_unknown_key"),
    pytest.param(["list_topics"], "mapping", id="step_not_mapping"),
    pytest.param([], "at least one step", id="no_steps"),
    pytest.param("find a chair and drive toward it", "list of steps", id="goal_text_as_steps"),
    pytest.param({"id": "s1", "capability": "list_topics"}, "list of steps", id="steps_as_mapping"),
    pytest.param([step("timed_move", {**MOVE, "message": {"data": math.nan}})], "JSON", id="not_json"),
    # An external action or service step: Synapse fills what a goal leaves out with zeros (x, y, yaw 0 of a
    # NavigateToPose: core/src/external-capability.ts:54-86), so only an explicit, complete goal or request is sent.
    pytest.param([step("nav_goal")], "inputs must be exactly", id="action_no_inputs"),
    pytest.param([step("nav_goal", {"x": 1.0, "y": 2.0, "yaw": 0.0})], "inputs must be exactly", id="action_x_y_yaw"),
    pytest.param([step("nav_goal", {"goal": NAV_GOAL, "x": 1.0})], "inputs must be exactly", id="action_extra_key"),
    pytest.param([step("nav_goal", {"request": NAV_GOAL})], "inputs must be exactly", id="action_as_request"),
    pytest.param([step("nav_goal", {"message": NAV_GOAL})], "inputs must be exactly", id="action_as_message"),
    pytest.param([step("nav_goal", {"goal": {}})], "non-empty mapping", id="action_empty_goal"),
    pytest.param([step("nav_goal", {"goal": [NAV_GOAL]})], "non-empty mapping", id="action_goal_list"),
    pytest.param([step("nav_goal", {"goal": "{{s0.outputs.goal}}"})], "non-empty mapping", id="action_templated"),
    pytest.param([step("nav_goal", {"goal": NAV_GOAL, "topic": "/cmd_vel"})], "inputs.topic", id="action_topic"),
    pytest.param([step("nav_topic", {"mode": "publish"})], "inputs must be exactly", id="action_and_topic_as_publish"),
    pytest.param([step("save_map")], "inputs must be exactly", id="service_no_inputs"),
    pytest.param([step("save_map", {"goal": SAVE_REQUEST})], "inputs must be exactly", id="service_as_goal"),
    pytest.param([step("save_map", {"request": SAVE_REQUEST, "mode": "publish"})], "inputs must be exactly",
                 id="service_extra_key"),
    pytest.param([step("save_map", {"request": [SAVE_REQUEST]})], "mapping", id="service_request_list"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("steps, expect", REFUSED_STEPS)
async def test_a_mission_step_that_could_go_around_the_guard_is_refused_before_sending(tmp_path, steps, expect):
    async with make_client(tmp_path, {"capabilities": MISSION_CAPS}) as client:
        with pytest.raises(ar.MissionNotAllowed, match=re.escape(expect)):
            await client.mission(steps)
    assert not recorded(tmp_path, "run_mission")
    line = log_lines(tmp_path)[-1]
    assert line["tool"] == "run_mission" and line["error"].startswith("MISSION_NOT_ALLOWED: ")


ALLOWED_STEPS = [
    pytest.param([step("timed_move", MOVE)], id="timed_move_manifest_topic"),
    pytest.param([step("gripper_set", {"mode": "publish", "message": {"data": True}})], id="gripper_set"),
    pytest.param([step("timed_move", MOVE, sid="a"), step("gripper_set", {"mode": "publish", "message": {"data": True}},
                                                          sid="b")], id="two_publishing_steps"),
    pytest.param([step("publish_topic", {"topic": ar.GUARD_DIRECT_TOPIC, "msg_type": ar.GUARD_DIRECT_TYPE,
                                         "message": TWIST})], id="publish_topic_msg_type"),
    pytest.param([step("publish", {"topic": GRIPPER_TOPIC, "type": GRIPPER_TYPE, "message": {"data": False}})],
                 id="skill_id_publish_route_allowlisted"),
    pytest.param([step("list_topics", sid="a"),
                  step("subscribe_once", {"topic": "/scan"}, sid="b", on_fail="continue",
                       retry={"max_attempts": 2, "backoff_ms": 10, "backoff_multiplier": 2})], id="reads"),
    pytest.param([step("wave", {"x": 1})], id="in_process_skill"),
    pytest.param([step("nav_goal", {"goal": NAV_GOAL})], id="action_goal"),
    pytest.param([step("nav_topic", {"goal": NAV_GOAL})], id="action_with_a_manifest_topic"),
    pytest.param([step("save_map", {"request": SAVE_REQUEST})], id="service_request"),
    pytest.param([step("save_map", {"request": {}})], id="service_empty_request"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("steps", ALLOWED_STEPS)
async def test_a_mission_inside_the_allowlist_is_sent_as_the_mission_form(tmp_path, steps):
    async with make_client(tmp_path, {"capabilities": MISSION_CAPS}) as client:
        mission_id, result = await client.mission(steps)
    assert mission_id.startswith("mn_") and result.status == "ok"
    assert recorded(tmp_path, "run_mission") == [{"tool": "run_mission",
                                                  "arguments": {"mission": {"robot_id": ROBOT, "steps": steps}}}]


@pytest.mark.anyio
async def test_the_goal_form_cannot_be_sent(tmp_path):
    async with make_client(tmp_path) as client:
        with pytest.raises(TypeError):
            await client.mission([step("list_topics")], goal="find a chair")
        await client.mission([step("list_topics")], name="named")
    (call,) = recorded(tmp_path, "run_mission")
    assert set(call["arguments"]) == {"mission"}
    assert call["arguments"]["mission"] == {"name": "named", "robot_id": ROBOT, "steps": [step("list_topics")]}


@pytest.mark.anyio
@pytest.mark.parametrize("status", ["ok", "error", "cancelled"])
async def test_a_structured_mission_result_is_returned_for_every_status(tmp_path, status):
    async with make_client(tmp_path, {"mission": {"status": status}}) as client:
        mission_id, result = await client.mission([step("list_topics", sid="a"), step("subscribe_once", sid="b")],
                                                  name="m1")
    assert result.status == status
    assert result.raw["mission_id"] == mission_id and result.summary == result.raw["summary"]
    assert result.summary.startswith("FAKE m1: ")
    assert [s["id"] for s in result.steps] == ["a", "b"]
    if status == "error":
        assert "\n" in result.summary and result.steps[0]["status"] == "error"


@pytest.mark.anyio
async def test_an_unstructured_mission_error_is_service_unavailable(tmp_path):
    async with make_client(tmp_path, {"is_error": {"run_mission": "FAKE mission.steps must be an array"}}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.mission([step("list_topics")])
    assert_code(info, ar.SERVICE_UNAVAILABLE, "mission.steps")


@pytest.mark.anyio
async def test_a_mission_that_outlasts_its_timeout_is_command_expired(tmp_path):
    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as info:
            await client.mission([step("list_topics")], timeout_s=0.5)
        assert time.monotonic() - started < 0.5 + 0.75
        with pytest.raises(ValueError, match="timeout_s"):
            await client.mission([step("list_topics")], timeout_s=0)
    assert_code(info, ar.COMMAND_EXPIRED, "still be running", "estop()")


# ------------------------------------------------------- missions: a caller's mission_id (patch v2)


MISSION_ID = "hive_nav_0123abcd"


@pytest.mark.anyio
async def test_a_mission_id_is_sent_top_level_and_names_the_result(tmp_path):
    async with make_client(tmp_path) as client:
        mission_id, result = await client.mission([step("list_topics")], mission_id=MISSION_ID)
        plain_id, _ = await client.mission([step("list_topics")])
    assert mission_id == MISSION_ID == result.raw["mission_id"] and plain_id != MISSION_ID
    first, second = recorded(tmp_path, "run_mission")
    assert first["arguments"] == {"mission": {"robot_id": ROBOT, "steps": [step("list_topics")]},
                                  "mission_id": MISSION_ID}
    assert set(second["arguments"]) == {"mission"}


BAD_MISSION_IDS = ["short_1", "x" * 81, "has space1", "dots.dots.", "slash/slash", "", 12345678, True]


@pytest.mark.anyio
@pytest.mark.parametrize("bad", BAD_MISSION_IDS)
async def test_a_malformed_mission_id_is_refused_before_sending(tmp_path, bad):
    async with make_client(tmp_path) as client:
        with pytest.raises(ValueError, match="mission_id") as info:
            await client.mission([step("list_topics")], mission_id=bad)
    assert not isinstance(info.value, ar.MissionNotAllowed)
    assert not recorded(tmp_path, "run_mission")


@pytest.mark.anyio
async def test_a_server_without_mission_ids_gets_none_and_still_runs_missions(tmp_path):
    async with make_client(tmp_path, {"run_mission_id": "absent"}) as client:
        with pytest.raises(ar.MissionNotAllowed, match="patch v2"):
            await client.mission([step("list_topics")], mission_id=MISSION_ID)
        _, result = await client.mission([step("list_topics")])
    assert result.status == "ok"
    assert [set(c["arguments"]) for c in recorded(tmp_path, "run_mission")] == [{"mission"}]


@pytest.mark.anyio
async def test_a_server_that_runs_the_mission_under_another_id_is_service_unavailable(tmp_path):
    async with make_client(tmp_path, {"run_mission_id": "ignore"}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.mission([step("list_topics")], mission_id=MISSION_ID)
    assert_code(info, ar.SERVICE_UNAVAILABLE, MISSION_ID, "ran the mission as 'mn_", "cannot be cancelled")


@pytest.mark.anyio
async def test_cancel_by_mission_id_ends_the_running_mission_cancelled(tmp_path):
    outcome = {}

    async def run(client):
        outcome["mission"] = await client.mission([step("list_topics")], mission_id=MISSION_ID)

    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        async with anyio.create_task_group() as tg:
            tg.start_soon(run, client)
            assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
            started = time.monotonic()
            outcome["cancel"] = await client.cancel(MISSION_ID, reason="operator stop")
        took = time.monotonic() - started
    assert outcome["cancel"] == ar.CancelResult(found=True, already_cancelled=False)
    mission_id, result = outcome["mission"]
    assert mission_id == MISSION_ID and result.status == "cancelled" and took < 2.0
    assert result.raw["cancellation_reason"] == "operator stop"


@pytest.mark.anyio
async def test_a_mission_id_in_use_is_refused_by_the_server_and_nothing_runs_twice(tmp_path):
    errors = []

    async def run(client):
        try:
            await client.mission([step("list_topics")], mission_id=MISSION_ID)
        except ar.AgenticRosError as exc:
            errors.append(exc)

    async with make_client(tmp_path, {"mission": {"delay_s": 2}}) as client:
        async with anyio.create_task_group() as tg:
            tg.start_soon(run, client)
            assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
            await run(client)
            assert len(errors) == 1 and "already running" in errors[0].message
            await client.cancel(MISSION_ID)
    assert len(errors) == 1 and errors[0].code == ar.SERVICE_UNAVAILABLE


async def assert_mission_ended_in_the_server(client):
    """A mission the server still runs holds its id ("already running"): a new one under it must be taken."""
    with pytest.raises(ar.AgenticRosError) as info:
        await client.mission([step("list_topics")], mission_id=MISSION_ID, timeout_s=0.3)
    assert info.value.code == ar.COMMAND_EXPIRED, str(info.value)


@pytest.mark.anyio
async def test_a_caller_that_gives_up_on_a_named_mission_cancels_it_in_the_server(tmp_path):
    # the instance's cancel arrives as a cancellation of the skill's task, while run_mission is in flight
    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        async with anyio.create_task_group() as tg:
            tg.start_soon(lambda: client.mission([step("list_topics")], mission_id=MISSION_ID))
            assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
            started = time.monotonic()
            tg.cancel_scope.cancel()
        took = time.monotonic() - started
        assert [c["arguments"]["mission_id"] for c in recorded(tmp_path, "mission_cancel")] == [MISSION_ID]
        assert took < 2.0
        await assert_mission_ended_in_the_server(client)


@pytest.mark.anyio
async def test_a_native_task_cancel_of_a_named_mission_cancels_it_and_still_propagates(tmp_path):
    # core/instance.py cancels with future.cancel() on run_coroutine_threadsafe: a plain asyncio Task.cancel()
    import asyncio

    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        task = asyncio.ensure_future(client.mission([step("list_topics")], mission_id=MISSION_ID))
        assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert [c["arguments"]["mission_id"] for c in recorded(tmp_path, "mission_cancel")] == [MISSION_ID]
        await assert_mission_ended_in_the_server(client)


@pytest.mark.anyio
async def test_a_named_mission_that_expires_is_cancelled_in_the_server(tmp_path):
    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.mission([step("list_topics")], mission_id=MISSION_ID, timeout_s=0.5)
        assert_code(info, ar.COMMAND_EXPIRED, "cancelled it")
        assert recorded(tmp_path, "mission_cancel")[0]["arguments"]["mission_id"] == MISSION_ID
        await assert_mission_ended_in_the_server(client)


@pytest.mark.anyio
async def test_an_unnamed_mission_given_up_on_sends_no_cancel(tmp_path):
    # no id to cancel by: estop() stays the caller's stop (the docstring says so)
    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        async with anyio.create_task_group() as tg:
            tg.start_soon(lambda: client.mission([step("list_topics")]))
            assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
            tg.cancel_scope.cancel()
        with pytest.raises(ar.AgenticRosError):
            await client.mission([step("list_topics")], timeout_s=0.3)
    assert not recorded(tmp_path, "mission_cancel")


@pytest.mark.anyio
async def test_a_refused_named_mission_never_cancels_the_one_that_holds_its_id(tmp_path):
    # "already running" is the other caller's mission: giving up on the refused call must leave it alone
    async with make_client(tmp_path, {"mission": {"delay_s": 30}}) as client:
        async with anyio.create_task_group() as tg:
            tg.start_soon(lambda: client.mission([step("list_topics")], mission_id=MISSION_ID))
            assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
            with pytest.raises(ar.AgenticRosError, match="already running"):
                await client.mission([step("list_topics")], mission_id=MISSION_ID)
            assert not recorded(tmp_path, "mission_cancel")
            await client.cancel(MISSION_ID)


# ---------------------------------------------------------------------- failures and their two codes


@pytest.mark.anyio
async def test_a_hanging_call_expires_at_its_own_timeout_and_the_server_stays_usable(tmp_path):
    client = make_client(tmp_path, {"hang": ["ros2_publish"]}, timeouts=replace(TESTING, publish=1.0))
    async with client:
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as info:
            await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, TWIST)
        elapsed = time.monotonic() - started
        assert (await client.topics()).total == 0
    assert_code(info, ar.COMMAND_EXPIRED, "ros2_publish")
    assert info.value.tool == "ros2_publish"
    assert 0.95 <= elapsed < 1.0 + 0.75


@pytest.mark.anyio
async def test_a_read_is_bounded_by_its_timeout_plus_the_margin(tmp_path):
    client = make_client(tmp_path, {"hang": ["ros2_subscribe_once"]}, timeouts=replace(TESTING, read=0.5))
    async with client:
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as info:
            await client.read("/scan", "sensor_msgs/msg/LaserScan", 500)
        elapsed = time.monotonic() - started
    assert_code(info, ar.COMMAND_EXPIRED)
    assert 0.95 <= elapsed < 1.0 + 0.75


@pytest.mark.anyio
async def test_is_error_is_service_unavailable(tmp_path):
    scenario = {"is_error": {"ros2_publish": "Transport not connected to Zenoh/ROS2."}}
    async with make_client(tmp_path, scenario) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, TWIST)
    assert_code(info, ar.SERVICE_UNAVAILABLE, "Transport not connected")


@pytest.mark.anyio
@pytest.mark.parametrize("text", [
    "Connection to ws://127.0.0.1:9 timed out",  # core/src/transport/rosbridge/client.ts:164
    "Not connected to rosbridge server",  # core/src/transport/rosbridge/client.ts:269
])
async def test_an_unreachable_rosbridge_is_service_unavailable_not_expired(tmp_path, text):
    """The car never got the command: the transport is down. A timeout in the text does not make it expired."""
    async with make_client(tmp_path, {"is_error": {"ros2_estop": text}}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.estop()
    assert_code(info, ar.SERVICE_UNAVAILABLE, text)


@pytest.mark.anyio
@pytest.mark.parametrize("text", [
    "Timeout waiting for camera frame on /camera/image_raw", "Request 7 timed out after 5000ms",
    "Timed out waiting for message on /x after 5000ms", "Publish timed out after 10s (Zenoh put may be hanging).",
])
async def test_a_server_timeout_text_is_command_expired(tmp_path, text):
    async with make_client(tmp_path, {"is_error": {"ros2_estop": text}}) as client:
        with pytest.raises(ar.AgenticRosError) as info:
            await client.estop()
    assert_code(info, ar.COMMAND_EXPIRED, text)


@pytest.mark.anyio
async def test_a_server_killed_during_a_call_is_service_unavailable_at_once(tmp_path):
    client = make_client(tmp_path, {"hang": ["ros2_publish"]}, timeouts=replace(TESTING, publish=30.0))
    outcome = {}

    async def publish():
        try:
            await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, TWIST)
        except ar.AgenticRosError as exc:
            outcome["error"], outcome["at"] = exc, time.monotonic()

    async with client:
        first = client.pid
        async with anyio.create_task_group() as tg:
            tg.start_soon(publish)
            assert await await_until(lambda: recorded(tmp_path, "ros2_publish"), 5.0)
            killed = time.monotonic()
            os.kill(first, signal.SIGKILL)
        assert outcome["at"] - killed < 2.0, "the death was not noticed before the timeout"
        assert outcome["error"].code == ar.SERVICE_UNAVAILABLE
        assert str(client.stderr_path) in str(outcome["error"])
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as later:
            await client.topics()
        assert time.monotonic() - started < 0.5 and later.value.code == ar.SERVICE_UNAVAILABLE
        assert client.pid is None
        await client.start()
        assert client.pid not in (None, first)
        assert (await client.topics()).total == 0


@pytest.mark.anyio
async def test_a_server_that_exits_during_a_call_is_service_unavailable(tmp_path):
    async with make_client(tmp_path, {"exit_on": {"ros2_estop": "exit"}}) as client:
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as info:
            await client.estop()
        assert time.monotonic() - started < 2.0
    assert_code(info, ar.SERVICE_UNAVAILABLE, "exited")


@pytest.mark.anyio
async def test_a_call_before_start_or_after_aclose_fails_fast(tmp_path):
    client = make_client(tmp_path)
    started = time.monotonic()
    with pytest.raises(ar.AgenticRosError) as info:
        await client.topics()
    assert_code(info, ar.SERVICE_UNAVAILABLE, "start()")
    await client.start()
    await client.aclose()
    with pytest.raises(ar.AgenticRosError) as after:
        await client.estop()
    assert_code(after, ar.SERVICE_UNAVAILABLE, "start()")
    assert time.monotonic() - started < TESTING.start


# ------------------------------------------------------------------------------------ the call log


@pytest.mark.anyio
async def test_every_call_writes_one_log_line_with_exactly_seven_keys(tmp_path):
    client = make_client(tmp_path)
    async with client:
        await client.topics()
        with pytest.raises(ar.PublishNotAllowed):
            await client.publish("/cmd_vel", ar.GUARD_DIRECT_TYPE, TWIST)
        with pytest.raises(ar.MissionNotAllowed):
            await client.mission([step("drive_base")])
        with pytest.raises(ar.ServiceNotAllowed):
            await client.service("/hive/ping", "std_srvs/srv/Trigger")
        with pytest.raises(ValueError):
            await client.read("/scan", "sensor_msgs/msg/LaserScan", 0)
    with pytest.raises(ar.AgenticRosError):
        await client.estop()
    lines = log_lines(tmp_path)
    assert [line["tool"] for line in lines] == START_TOOLS + [
        "ros2_list_topics", "ros2_publish", "run_mission", "ros2_service_call", "ros2_subscribe_once", "ros2_estop",
    ]
    assert all(set(line) == LOG_KEYS for line in lines)
    assert [line["ok"] for line in lines] == [True] * 3 + [False] * 5
    codes = [None if line["error"] is None else line["error"].split(": ", 1)[0] for line in lines]
    assert codes == [None] * 3 + [
        "PUBLISH_NOT_ALLOWED", "MISSION_NOT_ALLOWED", "SERVICE_NOT_ALLOWED", "INVALID_ARGUMENT", "SERVICE_UNAVAILABLE",
    ]
    for line in lines:
        assert line["robot_id"] == ROBOT and re.fullmatch(r"[0-9a-f]{12}", line["args_digest"])
        assert isinstance(line["ms"], (int, float)) and line["ms"] >= 0
        assert abs(line["ts"] - time.time()) < 120


@pytest.mark.anyio
async def test_the_log_digests_the_canonical_arguments_and_never_logs_raw_values(tmp_path):
    marker = "raw-value-never-logged-4711"
    message = {"data": True, "note": marker}
    async with make_client(tmp_path) as client:
        await client.publish(GRIPPER_TOPIC, GRIPPER_TYPE, message)
        with pytest.raises(ar.PublishNotAllowed):
            await client.publish("/other", GRIPPER_TYPE, message)
    canonical = json.dumps({"topic": GRIPPER_TOPIC, "type": GRIPPER_TYPE, "message": message},
                           sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    published = [line for line in log_lines(tmp_path) if line["tool"] == "ros2_publish"]
    assert published[0]["args_digest"] == hashlib.sha256(canonical.encode()).hexdigest()[:12]
    assert marker not in (tmp_path / "logs" / "calls.jsonl").read_text()


@pytest.mark.anyio
async def test_concurrent_calls_write_whole_lines(tmp_path):
    topics = [{"name": f"/t{i}", "type": "std_msgs/msg/String"} for i in range(40)]
    async with make_client(tmp_path, {"topics": topics}) as client:
        async with anyio.create_task_group() as tg:
            for _ in range(25):
                tg.start_soon(client.topics)
    text = (tmp_path / "logs" / "calls.jsonl").read_text()
    assert text.endswith("\n") and len(text.splitlines()) == len(START_TOOLS) + 25
    assert all(set(json.loads(line)) == LOG_KEYS for line in text.splitlines())


@pytest.mark.anyio
async def test_a_logged_error_message_is_at_most_300_characters(tmp_path):
    async with make_client(tmp_path, {"is_error": {"ros2_list_topics": "x" * 1000}}) as client:
        with pytest.raises(ar.AgenticRosError):
            await client.topics()
    code, _, message = log_lines(tmp_path)[-1]["error"].partition(": ")
    assert code == ar.SERVICE_UNAVAILABLE and 0 < len(message) <= 300


# ------------------------------------------------------------------------- the server's lifetime


@pytest.mark.anyio
async def test_aclose_leaves_no_server_and_start_works_again(tmp_path):
    client = make_client(tmp_path)
    await client.start()
    first = client.pid
    await client.aclose()
    assert client.pid is None
    assert await await_until(lambda: gone(first), 5.0)
    await client.start()
    second = client.pid
    assert second not in (None, first)
    await client.aclose()
    await client.aclose()
    assert await await_until(lambda: not server_pids(tmp_path), 5.0)


@pytest.mark.anyio
async def test_calls_overlap_cancel_answers_while_a_mission_runs(tmp_path):
    times = {}
    async with make_client(tmp_path, {"mission": {"delay_s": 2.0}}) as client:

        async def run():
            await client.mission([step("list_topics")])
            times["mission"] = time.monotonic()

        async with anyio.create_task_group() as tg:
            tg.start_soon(run)
            assert await await_until(lambda: recorded(tmp_path, "run_mission"), 5.0)
            result = await client.cancel("mn_not_running", reason="test")
            times["cancel"] = time.monotonic()
    assert times["cancel"] < times["mission"]
    assert result == ar.CancelResult(found=False, already_cancelled=False)


HOLDER = r"""
import json, sys
from pathlib import Path
import anyio
from hive_agent.act import agenticros as ar
doc = json.loads(Path(sys.argv[1]).read_text())

async def main():
    spec = ar.ServerSpec(command=tuple(doc["command"]), config_path=Path(doc["config_path"]), cwd=Path(doc["cwd"]),
                         env=doc["env"])
    client = ar.AgenticRos("robot_a", spec, log_path=Path(doc["log_path"]),
                           publish_allowlist=ar.publish_allowlist_for(None, None))
    async with client:
        Path(doc["pid_file"] + ".tmp").write_text(str(client.pid))
        Path(doc["pid_file"] + ".tmp").rename(doc["pid_file"])
        await anyio.sleep_forever()

anyio.run(main)
"""


def test_a_sigkilled_client_process_leaves_no_server(tmp_path):
    spec = make_spec(tmp_path)
    pid_file = tmp_path / "server.pid"
    doc = {"command": list(spec.command), "config_path": str(spec.config_path), "cwd": str(spec.cwd),
           "env": dict(spec.env), "log_path": str(tmp_path / "holder.jsonl"), "pid_file": str(pid_file)}
    (tmp_path / "holder.json").write_text(json.dumps(doc))
    env = {**os.environ, "PYTHONPATH": str(REPO / "hive_agent")}
    with open(tmp_path / "holder.err", "wb") as err:
        holder = subprocess.Popen([sys.executable, "-c", HOLDER, str(tmp_path / "holder.json")], env=env,
                                  stdout=subprocess.DEVNULL, stderr=err)
    try:
        assert wait_until(lambda: pid_file.exists() or holder.poll() is not None, 30.0)
        assert pid_file.exists(), (tmp_path / "holder.err").read_text()
        pid = int(pid_file.read_text())
        assert not gone(pid) and server_pids(tmp_path) == [pid]
        holder.send_signal(signal.SIGKILL)
        holder.wait(timeout=10)
        assert wait_until(lambda: gone(pid), 10.0), f"server {pid} outlived its SIGKILLed client"
    finally:
        if holder.poll() is None:
            holder.kill()


# ------------------------------------------------------------------ A11: the read-only peer session

PEER, BODY = "robot_b", ROBOT  # the verification source's server, and the body it reads for
PEER_CAMERA = "/camera/image_raw"


def peer_config(**changes):
    """A peer config as scripts/gen_agenticros_config.py writes it, then changed: {dotted path: value}, None deletes."""
    robot = {
        "cameraTopic": PEER_CAMERA, "capabilities": ["subscribe_once", "take_snapshot"], "default": True, "id": PEER,
        "kind": "rover", "name": PEER, "namespace": "",
        "profile": {"bindings": {"camera.rgb": PEER_CAMERA, "cmd_vel": ar.GUARD_DIRECT_TOPIC}, "features": ["camera"],
                    "schema": "synapse.profile.v1"},
        "safety": {"maxAngularVelocity": 2.0, "maxLinearVelocity": 0.3},
    }
    config = {
        "robot": {"cameraTopic": PEER_CAMERA, "name": PEER, "namespace": ""}, "robots": [robot],
        "rosbridge": {"reconnect": True, "reconnectInterval": 3000, "url": "ws://127.0.0.1:9091"},
        "safety": {"maxAngularVelocity": 2.0, "maxLinearVelocity": 0.3}, "skillPaths": ["agenticros/skills/hive-rc"],
        "teleop": {"cmdVelTopic": ar.GUARD_DIRECT_TOPIC}, "transport": {"mode": "rosbridge"},
    }
    for path, value in changes.items():
        doc, *keys, last = [config, *path.split(".")]
        for key in keys:
            doc = doc[int(key)] if isinstance(doc, list) else doc[key]
        if value is None:
            del doc[last]
        else:
            doc[last] = value
    return config


def make_peer(tmp_path, scenario=None, *, config=None, peer_for=BODY):
    spec = make_spec(tmp_path, scenario)
    spec.config_path.write_text(json.dumps(peer_config() if config is None else config))
    return ar.PeerSensing(PEER, spec, peer_for=peer_for, log_path=tmp_path / "logs" / "calls.jsonl",
                          timeouts=TESTING)


def test_the_peer_tools_are_the_two_reads():
    assert ar.PEER_TOOLS == frozenset({"ros2_camera_snapshot", "ros2_subscribe_once"})
    assert ar.PEER_CAPABILITIES == ("subscribe_once", "take_snapshot")


@pytest.mark.parametrize("peer_for, expect", [
    (PEER, "its own peer"), ("Robot-A", "peer_for"), (None, "peer_for"),
])
def test_a_peer_session_must_name_another_body(tmp_path, peer_for, expect):
    with pytest.raises(ValueError, match=expect):
        make_peer(tmp_path, peer_for=peer_for)


BAD_PEER_CONFIGS = [
    pytest.param({"robots.0.profile.features": ["base", "camera"]}, "feature base", id="mobile_base"),
    pytest.param({"robots.0.profile": None}, "profile", id="no_profile_is_a_base"),
    pytest.param({"robots.0.profile.features": "camera"}, "features", id="features_not_a_list"),
    pytest.param({"robots.0.profile.bindings.cmd_vel": "/cmd_vel"}, "cmd_vel", id="binding_car_topic"),
    pytest.param({"robots.0.profile.bindings.cmd_vel": None}, "cmd_vel", id="no_binding_means_literal_cmd_vel"),
    pytest.param({"teleop": None}, "teleop.cmdVelTopic", id="no_teleop_fallback"),
    pytest.param({"robots.0.capabilities": ["subscribe_once", "take_snapshot", "timed_move"]}, "capabilities",
                 id="a_moving_capability"),
    pytest.param({"robots.0.capabilities": None}, "capabilities", id="no_capability_allowlist"),
    pytest.param({"robots.0.id": "robot_c"}, "robot_c", id="another_cars_config"),
    pytest.param({"robots.0.namespace": "ns"}, "namespace", id="namespace"),
    pytest.param({"robots": []}, "exactly one", id="no_robot"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("changes, expect", BAD_PEER_CONFIGS)
async def test_a_peer_config_that_could_publish_is_refused_before_the_server_starts(tmp_path, changes, expect):
    peer = make_peer(tmp_path, config=peer_config(**changes))
    with pytest.raises(ar.AgenticRosError) as info:
        await peer.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, expect, "peer")
    assert not peer.stderr_path.exists(), "the server was spawned"
    assert server_pids(tmp_path) == []


@pytest.mark.anyio
async def test_a_two_robot_peer_config_is_refused(tmp_path):
    config = peer_config()
    config["robots"].append({**config["robots"][0], "id": "robot_c", "name": "robot_c"})
    peer = make_peer(tmp_path, config=config)
    with pytest.raises(ar.AgenticRosError) as info:
        await peer.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, "exactly one")
    assert not peer.stderr_path.exists()


@pytest.mark.anyio
async def test_a_peer_config_that_is_no_json_is_refused(tmp_path):
    peer = make_peer(tmp_path)
    peer._spec.config_path.write_text("{not json")
    with pytest.raises(ar.AgenticRosError) as info:
        await peer.start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, "JSON")
    assert not peer.stderr_path.exists()


@pytest.mark.anyio
async def test_a_peer_server_without_both_reads_is_refused(tmp_path):
    with pytest.raises(ar.AgenticRosError) as info:
        await make_peer(tmp_path, {"hide_tools": ["ros2_camera_snapshot"]}).start()
    assert_code(info, ar.SERVICE_UNAVAILABLE, "ros2_camera_snapshot")
    assert recorded(tmp_path) == []


@pytest.mark.anyio
async def test_a_peer_start_calls_no_tool(tmp_path):
    async with make_peer(tmp_path) as peer:
        assert peer.pid is not None
    assert recorded(tmp_path) == []


@pytest.mark.anyio
async def test_peer_reads_reach_the_server_and_are_logged_as_peer(tmp_path):
    snap = {"topic": PEER_CAMERA, "width": 4, "height": 3, "mime_type": "image/png",
            "image_b64": base64.b64encode(IMAGE).decode()}
    async with make_peer(tmp_path, {"snapshot": snap, "reads": {"/info": {"data": "x"}}}) as peer:
        frame = await peer.snapshot(timeout_ms=1500)
        read = await peer.read("/info", "std_msgs/msg/String", 500)
    assert frame.data == IMAGE and read.message == {"data": "x"}
    assert [c["tool"] for c in recorded(tmp_path)] == ["ros2_camera_snapshot", "ros2_subscribe_once"]
    lines = log_lines(tmp_path)
    assert [(line["tool"], line["robot_id"], line["peer_for"], line["ok"]) for line in lines] == [
        ("ros2_camera_snapshot", PEER, BODY, True), ("ros2_subscribe_once", PEER, BODY, True)]
    assert all(set(line) == LOG_KEYS | {"peer_for"} for line in lines)


TWIST_ZERO = {"linear": {"x": 0.0, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}}
PEER_REFUSED = [
    pytest.param("ros2_publish", lambda p: p.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, TWIST_ZERO),
                 id="publish"),
    pytest.param("ros2_estop", lambda p: p.estop(), id="estop"),
    pytest.param("ros2_service_call", lambda p: p.service("/s", "std_srvs/srv/Trigger"), id="service"),
    pytest.param("run_mission", lambda p: p.mission([step("timed_move", {"v": 0.1})]), id="mission"),
    pytest.param("mission_cancel", lambda p: p.cancel("mission_0001"), id="cancel"),
    pytest.param("ros2_list_topics", lambda p: p.topics(), id="topics"),
    pytest.param("ros2_list_capabilities", lambda p: p.capabilities(), id="capabilities"),
]


@pytest.mark.anyio
@pytest.mark.parametrize("tool, call", PEER_REFUSED)
async def test_every_other_peer_call_raises_before_the_server(tmp_path, tool, call):
    async with make_peer(tmp_path) as peer:
        with pytest.raises(ValueError, match="not one this client calls"):
            await call(peer)
    assert recorded(tmp_path) == []
    (line,) = log_lines(tmp_path)
    assert (line["tool"], line["ok"], line["peer_for"]) == (tool, False, BODY)
