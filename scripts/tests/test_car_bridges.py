"""scripts/car_bridges_up.sh / car_bridges_down.sh (Phase A12): on the desktop, one rosbridge per real car on this
machine (127.0.0.1:<rosbridge_port>), in that car's domain, for its AgenticROS server and rosbridge_probe.py.

Bad cases first. A stand-in ros2 (HIVE_TEST_BIN) records its arguments and environment and answers /rosapi/topics as
a rosbridge would. What only Phase D proves (D0 step 5 iv, the first desktop fleet_up): a real rosbridge in a real
car's domain, under the measured car_rmw, discovering the car through its static peer and listing the car's own
/cmd_vel subscriber.
"""
import json
import os
import signal
import socket
import subprocess
import time
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
UP = SCRIPTS / "car_bridges_up.sh"
DOWN = SCRIPTS / "car_bridges_down.sh"
JAZZY = Path("/opt/ros/jazzy/setup.bash")
ROS_SITE = "/opt/ros/jazzy/lib/python3.12/site-packages"
CAR_RMW = "rmw_cyclonedds_cpp"
CARS = [("camera_01", 42, 9091, "192.168.50.11"), ("lidar_01", 43, 9092, "192.168.50.12"),
        ("gripper_01", 44, 9093, "192.168.50.13")]
PORTS = [port for _, _, port, _ in CARS]
# What a caller's shell may carry in: the bridge's environment must not keep any of it.
STALE = {"RMW_IMPLEMENTATION": "stale_rmw", "ROS_DOMAIN_ID": "5", "ROS_LOCALHOST_ONLY": "1",
         "CYCLONEDDS_URI": "stale_uri", "ROS_STATIC_PEERS": "10.9.9.9"}

STAND_IN = r'''#!/usr/bin/python3
"""Stand-in ros2 of test_car_bridges.py: records argv and the ROS environment, then answers /rosapi/topics on the
launch line's port:= with FAKE_TOPICS (comma separated) until SIGINT/SIGTERM."""
import asyncio, json, os, signal, sys
from pathlib import Path
import tornado.web, tornado.websocket

args = sys.argv[1:]
port = int(next(a.split(":=", 1)[1] for a in args if a.startswith("port:=")))
names = ("RMW_IMPLEMENTATION", "ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_STATIC_PEERS",
         "ROS_LOCALHOST_ONLY", "CYCLONEDDS_URI", "PYTHONPATH", "SCRATCH_WS_SOURCED", "PATH")
record = {"argv": args, "env": {k: os.environ[k] for k in names if k in os.environ}, "pid": os.getpid(),
          "pgid": os.getpgid(0)}
Path(os.environ["FAKE_RECORD_DIR"], f"{port}.json").write_text(json.dumps(record))
topics = [t for t in os.environ.get("FAKE_TOPICS", "").split(",") if t]


class Bridge(tornado.websocket.WebSocketHandler):
    def on_message(self, raw):
        msg = json.loads(raw)
        if msg.get("op") == "call_service" and msg.get("service") == "/rosapi/topics":
            self.write_message(json.dumps({"op": "service_response", "id": msg.get("id"), "result": True,
                                           "values": {"topics": topics, "types": ["x/msg/Y"] * len(topics)}}))


async def main():
    tornado.web.Application([(r"/", Bridge)]).listen(port, address="127.0.0.1")
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    await stop.wait()

asyncio.run(main())
'''


def listening(port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


needs_ros = pytest.mark.skipif(not JAZZY.is_file(), reason="needs /opt/ros/jazzy")
ports_free = pytest.mark.skipif(any(listening(port) for port in PORTS),
                                reason="a port of 9091-9093 listens (a fleet or the emulators are up)")


def fleet_root(tmp_path, filled=True, car_rmw=CAR_RMW):
    """A fleet root (HIVE_FLEET_ROOT) from the repo's own fleet files: the desktop's car_rmw and cars filled as asked
    (filled=False makes every car a placeholder, whatever the real desktop file has filled in)."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "fleet.laptop.yaml").write_text((REPO / "fleet.laptop.yaml").read_text())
    doc = yaml.safe_load((REPO / "fleet.desktop.yaml").read_text())
    doc["car_rmw"] = car_rmw
    for robot in doc["robots"]:
        for rid, _, _, ip in CARS:
            if robot["id"] == rid:
                robot.update(ip=ip if filled else None, placeholder=not filled)
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return root


def scratch_ws(tmp_path):
    """A workspace (HIVE_WS) whose install/setup.bash marks that it was sourced and puts a rosbridge_library of its
    own first on PYTHONPATH, as a built overlay in ~/hive_ws/install would."""
    ws = tmp_path / "ws"
    pkg = ws / "install/site/rosbridge_library"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (ws / "install/setup.bash").write_text(
        f'export SCRATCH_WS_SOURCED=1\nexport PYTHONPATH="{ws}/install/site${{PYTHONPATH:+:$PYTHONPATH}}"\n')
    return ws


@pytest.fixture
def stand_in(tmp_path):
    """(bin dir with the stand-in ros2, record dir, scratch workspace); every process group it recorded is killed
    afterwards."""
    bin_dir, records = tmp_path / "bin", tmp_path / "records"
    bin_dir.mkdir()
    records.mkdir()
    ros2 = bin_dir / "ros2"
    ros2.write_text(STAND_IN)
    ros2.chmod(0o755)
    yield bin_dir, records, scratch_ws(tmp_path)
    for rec in records.glob("*.json"):
        try:
            os.killpg(json.loads(rec.read_text())["pgid"], signal.SIGKILL)
        except ProcessLookupError:
            pass


def run(script, root, stand_in, *args, profile="desktop", topics="/cmd_vel,/rosout", ready_s="20"):
    bin_dir, records, ws = stand_in
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(Path.home()), "LANG": "C.UTF-8",
           "HIVE_FLEET": profile, "HIVE_FLEET_ROOT": str(root), "HIVE_TEST_BIN": str(bin_dir),
           "FAKE_RECORD_DIR": str(records), "FAKE_TOPICS": topics, "HIVE_WS": str(ws), "CAR_BRIDGES_READY_TIMEOUT_S": ready_s, **STALE}
    proc = subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True, timeout=180,
                          check=False)
    print(proc.stdout, proc.stderr)
    return proc


def last_line(proc):
    return proc.stdout.rstrip().splitlines()[-1]


def recorded(stand_in):
    return {int(p.stem): json.loads(p.read_text()) for p in stand_in[1].glob("*.json")}


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # a zombie still answers kill 0: count it as gone
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except (OSError, IndexError):
        return False


def gone_within(pids, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not any(alive(pid) for pid in pids):
            return True
        time.sleep(0.2)
    return False


# ----------------------------------------------------------------------------------------------- refusals first
def test_the_laptop_profile_is_refused(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    proc = run(UP, root, stand_in, profile="laptop")
    assert proc.returncode == 1 and last_line(proc) == "CAR BRIDGES: FAIL"
    assert "REFUSED: profile laptop" in proc.stdout and "emulators_up.sh" in proc.stdout
    assert recorded(stand_in) == {} and not (root / "runs").exists()


def test_a_null_car_rmw_is_refused_before_anything_starts(tmp_path, stand_in):
    root = fleet_root(tmp_path, car_rmw=None)
    proc = run(UP, root, stand_in)
    assert proc.returncode == 1 and last_line(proc) == "CAR BRIDGES: FAIL"
    assert "REFUSED: no ROS environment for camera_01" in proc.stdout and "car_rmw" in proc.stdout
    assert recorded(stand_in) == {} and not (root / "runs").exists()


def test_a_placeholder_robot_is_refused_before_anything_starts(tmp_path, stand_in):
    root = fleet_root(tmp_path, filled=False)
    proc = run(UP, root, stand_in)
    assert proc.returncode == 1 and last_line(proc) == "CAR BRIDGES: FAIL"
    assert "REFUSED: no ROS environment for camera_01" in proc.stdout and "placeholder" in proc.stdout
    assert recorded(stand_in) == {} and not (root / "runs").exists()


def test_an_unknown_or_repeated_robot_is_refused(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    proc = run(UP, root, stand_in, "--robot", "nope_01")
    assert proc.returncode == 1 and "REFUSED: unknown robot id 'nope_01'" in proc.stdout
    proc = run(UP, root, stand_in, "--robot", "lidar_01", "--robot", "lidar_01")
    assert proc.returncode == 1 and "REFUSED: a --robot is given twice" in proc.stdout
    assert recorded(stand_in) == {}


@needs_ros
@ports_free
def test_no_workspace_install_is_refused_before_anything_starts(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    (stand_in[2] / "install/setup.bash").unlink()
    proc = run(UP, root, stand_in)
    assert proc.returncode == 1 and last_line(proc) == "CAR BRIDGES: FAIL"
    assert f"REFUSED: no {stand_in[2]}/install/setup.bash: build the workspace first" in proc.stdout
    assert recorded(stand_in) == {} and not (root / "runs").exists()


@needs_ros
@ports_free
def test_a_port_already_listening_is_refused_and_its_holder_named(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    with socket.socket() as holder:
        holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind(("127.0.0.1", 9092))
        holder.listen()
        proc = run(UP, root, stand_in)
    assert proc.returncode == 1 and last_line(proc) == "CAR BRIDGES: FAIL"
    line = next(ln for ln in proc.stdout.splitlines() if "REFUSED: port 9092 (lidar_01) already listens" in ln)
    assert f"pid={os.getpid()}" in line and "pytest" in line
    assert recorded(stand_in) == {} and not (root / "runs").exists()


@needs_ros
@ports_free
def test_a_bridge_that_does_not_list_the_cars_cmd_topic_fails_and_all_are_stopped(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    proc = run(UP, root, stand_in, topics="/rosout", ready_s="4")
    assert proc.returncode == 1 and last_line(proc) == "CAR BRIDGES: FAIL"
    assert "the rosbridge of camera_01 is not up within 4 s: /rosapi/topics answers without /cmd_vel" in proc.stdout
    started = recorded(stand_in)
    assert sorted(started) == PORTS
    assert gone_within([rec["pid"] for rec in started.values()])
    assert not any(listening(port) for port in PORTS)
    assert not (root / "runs/car_bridges/current.env").exists()


@needs_ros
@ports_free
def test_the_sim_robot_is_skipped_not_bridged(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    proc = run(UP, root, stand_in, "--robot", "sim_amr_01", "--dry-run")
    assert proc.returncode == 0 and last_line(proc) == "CAR BRIDGES: PLANNED (dry run, nothing started)"
    assert "skip sim_amr_01: the sim robot, its rosbridge is scripts/sim_up.sh's" in proc.stdout
    assert "nothing to start" in proc.stdout and recorded(stand_in) == {}


# ----------------------------------------------------------------------------------------------- the plan, the start
@needs_ros
@ports_free
def test_dry_run_plans_each_car_in_its_domain_and_starts_nothing(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    proc = run(UP, root, stand_in, "--dry-run")
    assert proc.returncode == 0 and last_line(proc) == "CAR BRIDGES: PLANNED (dry run, nothing started)"
    out = proc.stdout
    for rid, domain, port, ip in CARS:
        assert f"plan {rid}: domain {domain}, ws://127.0.0.1:{port}, UP when /rosapi/topics lists /cmd_vel" in out
        env_line = next(ln for ln in out.splitlines() if ln.startswith("[car_bridges]   env ")
                        and f"ROS_STATIC_PEERS={ip} " in ln)
        assert f"ROS_DOMAIN_ID={domain} " in env_line and f"RMW_IMPLEMENTATION={CAR_RMW} " in env_line
        assert "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST " in env_line
        assert "--unset=ROS_LOCALHOST_ONLY" in env_line and "--unset=CYCLONEDDS_URI" in env_line
        assert env_line.endswith(f"+ {stand_in[2]}/install/setup.bash:")  # the workspace after the car's ROS
        assert (f"setsid ros2 launch rosbridge_server rosbridge_websocket_launch.xml port:={port} address:=127.0.0.1"
                in out)
    assert "skip sim_amr_01" in out
    assert recorded(stand_in) == {} and not (root / "runs").exists()


@needs_ros
@ports_free
def test_up_starts_one_bridge_per_car_in_its_domain_and_down_stops_them(tmp_path, stand_in):
    root = fleet_root(tmp_path)
    proc = run(UP, root, stand_in)
    assert proc.returncode == 0 and last_line(proc) == "CAR BRIDGES: UP"
    started = recorded(stand_in)
    assert sorted(started) == PORTS
    run_dirs = list((root / "runs/car_bridges").glob("2*"))
    assert len(run_dirs) == 1
    for rid, domain, port, ip in CARS:
        rec = started[port]
        assert rec["argv"] == ["launch", "rosbridge_server", "rosbridge_websocket_launch.xml", f"port:={port}",
                               "address:=127.0.0.1"]
        env = rec["env"]
        assert env["ROS_DOMAIN_ID"] == str(domain) and env["RMW_IMPLEMENTATION"] == CAR_RMW
        assert env["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST" and env["ROS_STATIC_PEERS"] == ip
        assert "ROS_LOCALHOST_ONLY" not in env and "CYCLONEDDS_URI" not in env
        assert env["SCRATCH_WS_SOURCED"] == "1"
        site = stand_in[2] / "install/site"
        path = env["PYTHONPATH"].split(":")
        assert path.index(str(site)) < path.index(ROS_SITE)  # the workspace in front of the ROS base
        # the stand-in first (HIVE_TEST_BIN), then the repo's .venv: rosbridge_websocket's #!/usr/bin/env python3
        assert env["PATH"].split(os.pathsep)[:2] == [str(stand_in[0]), str(REPO / ".venv" / "bin")]
        assert rec["pgid"] == rec["pid"] != os.getpgid(0)  # its own process group
        log = (run_dirs[0] / f"rosbridge_{rid}.log").read_text()
        assert f"rosbridge_library: {site}/rosbridge_library" in log
        assert f"{rid}: ws://127.0.0.1:{port} answers /rosapi/topics and lists /cmd_vel" in proc.stdout
        assert listening(port)

    again = run(UP, root, stand_in)
    assert again.returncode == 1 and "REFUSED: a car bridge started earlier is alive" in again.stdout
    assert all(alive(rec["pid"]) for rec in started.values())  # the refusal left the running bridges alone
    assert (root / "runs/car_bridges/current.env").is_file()

    down = run(DOWN, root, stand_in)
    assert down.returncode == 0 and last_line(down) == "CAR BRIDGES: DOWN"
    for rid, _, _, _ in CARS:
        assert f"{rid} (group " in down.stdout and "stopped by INT" in down.stdout
    assert gone_within([rec["pid"] for rec in started.values()])
    assert not any(listening(port) for port in PORTS)
    assert not (root / "runs/car_bridges/current.env").exists()
    nothing = run(DOWN, root, stand_in)
    assert nothing.returncode == 0 and "nothing to stop" in nothing.stdout
    assert last_line(nothing) == "CAR BRIDGES: DOWN"


# ----------------------------------------------------------------------------------------------- the wiring
def code_lines(path):
    return [line for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_fleet_up_and_down_use_the_car_bridges_on_the_desktop_only():
    up = "\n".join(code_lines(SCRIPTS / "fleet_up.sh"))
    block = up[up.index('if [ "$FLEET_PROFILE" = laptop ]; then'):]
    block = block[:block.index("\nfi\n")]
    laptop, desktop = block.split("\nelse\n")
    assert "emulators_up.sh" in laptop and "car_bridges" not in laptop
    assert "car_bridges_up.sh" in desktop and "emulators" not in desktop
    assert sum('bash "$HERE/car_bridges_up.sh"' in line for line in up.splitlines()) == 1
    assert any('"$BRIDGES_STARTED" -eq 1 ] && bash "$HERE/car_bridges_down.sh"' in line for line in up.splitlines())
    down = code_lines(SCRIPTS / "fleet_down.sh")
    calls = [n for n, line in enumerate(down) if "car_bridges_down.sh" in line]
    assert len(calls) == 1 and down[calls[0] - 1].strip() == 'if [ "$bridges" = 1 ] && [ "$profile" = desktop ]; then'
    stack = next(n for n, line in enumerate(down) if "car_stack_down.sh" in line)
    assert stack < calls[0]  # the guards' exit zeros go out before the bridges stop
