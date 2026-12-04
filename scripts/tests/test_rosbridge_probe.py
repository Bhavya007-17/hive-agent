"""Tests for scripts/rosbridge_probe.py: a robot seen through its rosbridge websocket.

Falsification first: the message checks and the probe are shown FAILING (bad step, no frame, silent lidar,
missing expected topic, nothing listening) before the same probe passes on a healthy stand-in. The
message handling runs on rosbridge JSON as recorded from a real rosbridge (inf -> null, uint8[] -> base64).
The integration tests start scripts/tests/stub_car.py and a rosbridge of their own in test domains 61 / 62 / 63
on ports 9161 / 9162 / 9164 and always stop them.
"""
import base64
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

import rosbridge_probe as rp

REPO = Path(__file__).resolve().parents[2]
STUB = REPO / "scripts" / "tests" / "stub_car.py"
VENV_BIN = REPO / ".venv" / "bin"  # first on the rosbridge's PATH (#!/usr/bin/env python3), as fleet_up.sh
LABEL = "stub (emulated)"

TOPICS_VALUES = {
    "topics": ["/camera/raw", "/client_count", "/cmd_vel", "/ros_data", "/scan"],
    "types": ["sensor_msgs/msg/Image", "std_msgs/msg/Int32", "geometry_msgs/msg/Twist", "std_msgs/msg/String",
              "sensor_msgs/msg/LaserScan"],
}
STUB_EXPECTED = {"/cmd_vel": "geometry_msgs/msg/Twist", "/scan": rp.SCAN_TYPE, "/camera/raw": rp.IMAGE_TYPE,
                 "/ros_data": rp.STRING_TYPE}


def scan_msg(ranges, frame_id="laser"):
    return {"header": {"stamp": {"sec": 1, "nanosec": 2}, "frame_id": frame_id}, "angle_min": -3.14159,
            "angle_max": 3.14159, "range_min": 0.15, "range_max": 12.0, "ranges": ranges}


def image_msg(width=16, height=12, step=48, encoding="rgb8", pixel=bytes((10, 20, 30))):
    data = base64.b64encode(pixel * (width * height)).decode()
    return {"header": {"stamp": {"sec": 1, "nanosec": 2}, "frame_id": "camera"}, "height": height, "width": width,
            "encoding": encoding, "is_bigendian": 0, "step": step, "data": data}


# ---------------------------------------------------------------- message handling: rejections


def reject(call, *args, error=rp.ProbeError):
    with pytest.raises(error) as excinfo:
        call(*args)
    print("REJECTED:", excinfo.value)
    return str(excinfo.value)


@pytest.mark.parametrize("values", [
    None, "Service /rosapi/topics does not exist", {"topics": ["/scan"]},
    {"topics": ["/scan", "/cmd_vel"], "types": ["sensor_msgs/msg/LaserScan"]}, {"topics": [1], "types": ["x"]},
])
def test_topics_response_outside_its_type_is_refused(values):
    assert "outside its type" in reject(rp.topics_from_response, values, error=rp.RosbridgeError)


@pytest.mark.parametrize("damage, expect", [
    (lambda m: m.update(step=49), "len(data) 576 but step * height is 49 * 12 = 588"),
    (lambda m: m.update(data="not base64 !!"), "not base64"),
    (lambda m: m.pop("encoding"), "missing or mistyped"),
    (lambda m: m.update(width=0), "missing or mistyped"),
    (lambda m: m.update(height=True), "missing or mistyped"),
    (lambda m: m.update(data=[10, 20, 30]), "missing or mistyped"),
])
def test_image_that_does_not_hold_its_promise_is_refused(damage, expect):
    message = image_msg()
    damage(message)
    assert expect in reject(rp.image_pixels, message)


def test_image_that_is_not_an_object_is_refused():
    assert "not an object" in reject(rp.image_pixels, None)


def test_scan_without_a_ranges_list_is_refused():
    assert "no ranges list" in reject(rp.scan_summary, [(0.0, {"header": {"frame_id": "laser"}})])


def test_png_refuses_an_unknown_encoding_and_a_short_step(tmp_path):
    summary, data = rp.image_pixels(image_msg(encoding="yuv422"))
    assert "cannot save encoding 'yuv422'" in reject(rp.save_png, tmp_path / "a.png", summary, data)
    short = {**image_msg(), "step": 24, "data": base64.b64encode(b"\x01" * (24 * 12)).decode()}
    summary, data = rp.image_pixels(short)
    assert "too small" in reject(rp.save_png, tmp_path / "b.png", summary, data)
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------- message handling: acceptance


def test_topics_response_becomes_a_topic_type_map():
    topics = rp.topics_from_response(TOPICS_VALUES)
    assert topics["/scan"] == rp.SCAN_TYPE and topics["/camera/raw"] == rp.IMAGE_TYPE and len(topics) == 5


def test_scan_summary_counts_null_as_not_finite_and_measures_the_rate():
    received = [(10.0 + 0.1 * i, scan_msg([None, 1.0, 1.1, None, 2.5, 0.2])) for i in range(11)]
    summary = rp.scan_summary(received)
    assert summary == {"count": 11, "rate_hz": pytest.approx(10.0), "frame_id": "laser", "ranges": 6, "finite": 4}
    assert rp.scan_summary([]) == {"count": 0, "rate_hz": None, "frame_id": None, "ranges": 0, "finite": 0}
    assert rp.scan_summary(received[:1])["rate_hz"] is None


def test_image_pixels_and_png_round_trip(tmp_path):
    import cv2

    summary, data = rp.image_pixels(image_msg())
    assert summary == {"width": 16, "height": 12, "step": 48, "encoding": "rgb8", "mean": pytest.approx(20.0),
                       "frame_id": "camera"}
    assert len(data) == 576
    rp.save_png(tmp_path / "deep" / "frame.png", summary, data)
    pixels = cv2.imread(str(tmp_path / "deep" / "frame.png"))
    assert pixels.shape == (12, 16, 3) and tuple(pixels[5, 7]) == (30, 20, 10)  # cv2 reads BGR


def test_expected_topics_come_from_facts_and_the_fleet_camera_keys():
    facts = {
        "drive.cmd_topic": {"value": "/cmd_vel"}, "drive.cmd_type": {"value": "geometry_msgs/msg/Twist"},
        "drive.debug_topics": {"value": ["/ros_data", "/esp_data"]},
        "lidar.topic": {"value": "/scan"}, "lidar.type": {"value": rp.SCAN_TYPE},
        "camera.topic": {"value": "/camera/image"}, "camera.type": {"value": rp.IMAGE_TYPE},
        "gripper.topic": {"value": None}, "gripper.type": {"value": None},
    }
    expected, notes = rp.expected_topics(facts, {"camera_topic": "/camera/raw", "camera_type": rp.IMAGE_TYPE})
    assert expected == {"/cmd_vel": "geometry_msgs/msg/Twist", "/scan": rp.SCAN_TYPE, "/camera/raw": rp.IMAGE_TYPE,
                        "/ros_data": rp.STRING_TYPE, "/esp_data": rp.STRING_TYPE}
    assert notes == []


def test_unknown_facts_become_notes_never_defaults():
    facts = {"drive.cmd_topic": {"value": None, "evidence": "unknown"},
             "lidar.topic": {"value": "/scan"}, "lidar.type": {"value": None, "evidence": "unknown"}}
    expected, notes = rp.expected_topics(facts, {})
    assert expected == {}
    assert any("lidar.topic is set but lidar.type is unknown" in note for note in notes)
    assert any("drive.cmd_topic is unknown" in note for note in notes)


# ---------------------------------------------------------------- probe_robot on a fake client


class FakeClient:
    """A rosbridge stand-in: `topics_map` is /rosapi/topics, `streams` {topic: [(t, msg)]} what collect returns."""

    def __init__(self, topics_map, streams, fail=None):
        self.topics_map, self.streams, self.fail, self.closed = topics_map, streams, fail, False

    def __call__(self, url):
        if self.fail == "connect":
            raise rp.RosbridgeError(f"cannot connect to {url} within 3 s (TimeoutError: ): is the rosbridge of this "
                                    "robot running?")
        self.url = url
        return self

    def topics(self):
        if self.fail == "topics":
            raise rp.RosbridgeError("service /rosapi/topics failed: 'Service /rosapi/topics does not exist'")
        return self.topics_map

    def collect(self, topic, msg_type, seconds, count=None):
        received = self.streams.get(topic, [])
        return received if count is None else received[:count]

    def close(self):
        self.closed = True


GOOD_TOPICS = rp.topics_from_response(TOPICS_VALUES)
GOOD_STREAMS = {"/scan": [(0.1 * i, scan_msg([None, 1.0, 2.0])) for i in range(36)], "/camera/raw": [(0.0, image_msg())]}


def run_probe(tmp_path, client, expected=None):
    lines = []
    problems = rp.probe_robot(LABEL, "ws://127.0.0.1:9161", STUB_EXPECTED if expected is None else expected, 5.0,
                              tmp_path, lines.append, connect=client)
    return problems, lines


BROKEN = [
    pytest.param(FakeClient(GOOD_TOPICS, GOOD_STREAMS, fail="connect"), "cannot connect", id="nothing_listening"),
    pytest.param(FakeClient(GOOD_TOPICS, GOOD_STREAMS, fail="topics"), "/rosapi/topics failed", id="rosapi_not_up"),
    pytest.param(FakeClient(GOOD_TOPICS, {**GOOD_STREAMS, "/scan": []}), "/scan delivered 0 messages",
                 id="silent_lidar"),
    pytest.param(FakeClient(GOOD_TOPICS, {**GOOD_STREAMS, "/scan": GOOD_STREAMS["/scan"][:1]}),
                 "/scan delivered 1 messages", id="one_scan_only"),
    pytest.param(FakeClient(GOOD_TOPICS, {**GOOD_STREAMS, "/scan": [(0.0, scan_msg([None, None])),
                                                                    (0.1, scan_msg([None, None]))]}),
                 "no finite range", id="scan_all_inf"),
    pytest.param(FakeClient(GOOD_TOPICS, {**GOOD_STREAMS, "/camera/raw": []}), "/camera/raw delivered no frame",
                 id="no_camera_frame"),
    pytest.param(FakeClient(GOOD_TOPICS, {**GOOD_STREAMS, "/camera/raw": [(0.0, image_msg(step=49))]}),
                 "step * height", id="image_step_mismatch"),
    pytest.param(FakeClient({k: v for k, v in GOOD_TOPICS.items() if k != "/scan"}, GOOD_STREAMS),
                 "expected topic /scan [sensor_msgs/msg/LaserScan] is not on the graph", id="lidar_node_dead"),
    pytest.param(FakeClient({**GOOD_TOPICS, "/cmd_vel": "std_msgs/msg/String"}, GOOD_STREAMS),
                 "expected topic /cmd_vel [geometry_msgs/msg/Twist] is there with type std_msgs/msg/String",
                 id="command_topic_wrong_type"),
]


@pytest.mark.parametrize("client, expect", BROKEN)
def test_probe_fails_a_broken_robot(tmp_path, client, expect):
    problems, _ = run_probe(tmp_path, client)
    print("REJECTED:", problems)
    assert problems and all(problem.startswith(f"{LABEL}: ") for problem in problems)
    assert any(expect in problem for problem in problems)
    assert client.fail == "connect" or client.closed


def test_probe_passes_a_healthy_fake_and_saves_the_frame(tmp_path):
    client = FakeClient(GOOD_TOPICS, GOOD_STREAMS)
    problems, lines = run_probe(tmp_path, client)
    assert problems == [], problems
    assert all(line.startswith(f"{LABEL}: ") for line in lines)
    assert f"{LABEL}: topic /scan [sensor_msgs/msg/LaserScan]" in lines
    assert any("scan /scan: 36 messages in 5 s, 10.00 Hz, frame_id 'laser', 3 ranges, 2 finite" in line
               for line in lines)
    assert (tmp_path / "stub_camera_raw.png").is_file()
    assert any("mean pixel value 20.0" in line and "16x12, rgb8" in line for line in lines)
    assert client.closed


# ---------------------------------------------------------------- CLI on the real fleet files, fake rosbridge


def test_cli_probes_every_robot_of_the_laptop_fleet_and_labels_it_emulated(tmp_path, capsys):
    urls = []

    def connect(url):
        urls.append(url)
        raise rp.RosbridgeError(f"cannot connect to {url} within 3 s (TimeoutError: ): is the rosbridge of this "
                                "robot running?")

    status = rp.main(["--frame-dir", str(tmp_path)], environ={"HIVE_FLEET": "laptop"}, connect=connect)
    out = capsys.readouterr().out.splitlines()
    print("\n".join(out))
    assert status == 1 and out[-1] == "ROSBRIDGE PROBE: FAIL (4 problems)"
    assert urls == ["ws://127.0.0.1:9091", "ws://127.0.0.1:9092", "ws://127.0.0.1:9093", "ws://127.0.0.1:9094"]
    assert sum("(emulated): connecting to" in line for line in out) == 3
    assert sum("sim_amr_01 (sim): connecting to" in line for line in out) == 1  # the sim robot: never emulated
    assert not any("(observed)" in line for line in out)


def test_cli_passes_when_every_robot_delivers(tmp_path, capsys):
    import emulator_config

    cars = {car["rosbridge_port"]: car["facts"] for car in emulator_config.build(REPO)["cars"]}
    cars[9094] = rp.body.resolve(REPO / "robots", "sim_amr_01", "laptop")  # the sim robot: its body's topics

    def connect(url):
        facts = cars[int(url.rsplit(":", 1)[1])]
        expected, _ = rp.expected_topics(facts, {})
        streams = {topic: GOOD_STREAMS["/scan"] for topic, kind in expected.items() if kind == rp.SCAN_TYPE}
        streams.update({topic: GOOD_STREAMS["/camera/raw"] for topic, kind in expected.items() if kind == rp.IMAGE_TYPE})
        return FakeClient(expected, streams)(url)

    status = rp.main(["--frame-dir", str(tmp_path), "--seconds", "5"], environ={"HIVE_FLEET": "laptop"},
                     connect=connect)
    out = capsys.readouterr().out.splitlines()
    print("\n".join(out))
    assert status == 0 and out[-1] == "ROSBRIDGE PROBE: PASS"
    assert sorted(p.name for p in tmp_path.glob("*.png")) == [
        "camera_01_camera_camera_color_image_raw.png", "sim_amr_01_camera_camera_color_image_raw.png"]


def test_cli_refuses_a_placeholder_robot_of_the_desktop_fleet(tmp_path, capsys):
    # B1: the real fleet.desktop.yaml has its three cars filled; lidar_01 is made a placeholder in a scratch fleet
    import yaml

    root = tmp_path / "root"
    root.mkdir()
    (root / "robots").symlink_to(REPO / "robots")
    shutil.copy(REPO / "fleet.laptop.yaml", root / "fleet.laptop.yaml")
    doc = yaml.safe_load((REPO / "fleet.desktop.yaml").read_text())
    next(robot for robot in doc["robots"] if robot["id"] == "lidar_01").update(ip=None, placeholder=True)
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    status = rp.main(["--root", str(root), "--robot", "lidar_01", "--frame-dir", str(tmp_path)],
                     environ={"HIVE_FLEET": "desktop"}, connect=None)
    out = capsys.readouterr().out
    print(out)
    assert status == 1 and "is a placeholder" in out and "(observed)" in out and "(emulated)" not in out


def test_cli_dials_this_machine_for_a_filled_desktop_fleet(tmp_path, capsys):
    """A12: on the desktop each car's rosbridge runs here (scripts/car_bridges_up.sh), never on the car (rule 4)."""
    import yaml

    root = tmp_path / "root"
    root.mkdir()
    (root / "robots").symlink_to(REPO / "robots")
    shutil.copy(REPO / "fleet.laptop.yaml", root / "fleet.laptop.yaml")
    doc = yaml.safe_load((REPO / "fleet.desktop.yaml").read_text())
    doc["car_rmw"] = "rmw_cyclonedds_cpp"
    cars = [robot for robot in doc["robots"] if not robot.get("sim", False)]
    doc["robots"] = cars
    for n, robot in enumerate(cars):
        robot.update(ip=f"192.168.50.{11 + n}", placeholder=False)
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    urls = []

    def connect(url):
        urls.append(url)
        raise rp.RosbridgeError(f"cannot connect to {url}")

    status = rp.main(["--root", str(root), "--frame-dir", str(tmp_path)], environ={"HIVE_FLEET": "desktop"},
                     connect=connect)
    out = capsys.readouterr().out
    print(out)
    assert status == 1 and "(observed)" in out
    assert urls == ["ws://127.0.0.1:9091", "ws://127.0.0.1:9092", "ws://127.0.0.1:9093"]


def test_cli_unknown_robot_and_bad_options(tmp_path, capsys):
    assert rp.main(["--robot", "tank_07"], environ={"HIVE_FLEET": "laptop"}, connect=None) == 1
    assert "unknown robot id 'tank_07'" in capsys.readouterr().out
    for argv in (["--seconds", "0"], ["--seconds", "soon"], ["--frobnicate"]):
        with pytest.raises(SystemExit) as excinfo:
            rp.main(argv, environ={"HIVE_FLEET": "laptop"}, connect=None)
        assert excinfo.value.code == 2


# ---------------------------------------------------------------- integration: stub car + a real rosbridge


def listening(port):
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def stop_group(process):
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, number)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            pass


@contextmanager
def stub_with_rosbridge(domain, port, *stub_args):
    """stub_car.py and a rosbridge in one test domain; the url once the stub's topics show through rosapi."""
    pytest.importorskip("rclpy", reason="rclpy is not importable: source scripts/ros_local_env.sh to run this test")
    if shutil.which("ros2") is None:
        pytest.skip("ros2 is not on PATH: source scripts/ros_local_env.sh to run this test")
    assert not listening(port), f"port {port} is already in use"
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "PATH": f"{VENV_BIN}{os.pathsep}{os.environ.get('PATH', '')}"}
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL, "start_new_session": True, "env": env}
    started = [
        subprocess.Popen([sys.executable, str(STUB), "--domain", str(domain), "--hold", "180", *stub_args], **quiet),
        subprocess.Popen(["ros2", "launch", "rosbridge_server", "rosbridge_websocket_launch.xml", f"port:={port}",
                          "address:=127.0.0.1"], **quiet),
    ]
    url = f"ws://127.0.0.1:{port}"
    try:
        deadline, ready = time.monotonic() + 60, False
        while not ready and time.monotonic() < deadline:
            time.sleep(0.5)
            if listening(port):
                try:
                    with rp.RosbridgeClient(url) as client:
                        ready = set(STUB_EXPECTED) <= set(client.topics())
                except rp.RosbridgeError:
                    ready = False
        assert ready, f"stub car and rosbridge did not come up in domain {domain} on port {port}"
        yield url
    finally:
        for process in started:
            stop_group(process)


def test_nothing_listening_fails_in_bounded_time(tmp_path):
    assert not listening(9163)
    started = time.monotonic()
    problems = rp.probe_robot(LABEL, "ws://127.0.0.1:9163", STUB_EXPECTED, 5.0, tmp_path, print)
    elapsed = time.monotonic() - started
    print(f"REJECTED after {elapsed:.1f} s:", problems)
    assert len(problems) == 1 and "cannot connect to ws://127.0.0.1:9163" in problems[0]
    assert elapsed < 10


def test_a_real_rosbridge_comes_up_with_a_python3_without_tornado_first_on_path(tmp_path, monkeypatch):
    """rosbridge_websocket and rosapi_node start with #!/usr/bin/env python3. A python3 without the system's
    dist-packages (no tornado) first on the caller's PATH, as on the desktop at S2, must not keep the bridge down:
    the fixture puts the repo's .venv first, as scripts/fleet_up.sh does."""
    if subprocess.run(["/usr/bin/python3", "-c", "import tornado"], capture_output=True).returncode != 0:
        pytest.skip("/usr/bin/python3 cannot import tornado: no rosbridge on this machine")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    hostile = bin_dir / "python3"
    hostile.write_text('#!/bin/sh\nexec /usr/bin/python3 -S "$@"\n')
    hostile.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    assert shutil.which("python3") == str(hostile)
    refused = subprocess.run(["python3", "-c", "import tornado"], capture_output=True, text=True)
    assert refused.returncode == 1 and "No module named 'tornado'" in refused.stderr  # the bad interpreter is first
    with stub_with_rosbridge(63, 9164) as url:
        with rp.RosbridgeClient(url) as client:
            assert set(STUB_EXPECTED) <= set(client.topics())
    assert not listening(9164)


def test_silent_lidar_fails_then_a_healthy_stub_passes_through_a_real_rosbridge(tmp_path):
    with stub_with_rosbridge(62, 9162, "--no-scan") as url:
        problems = rp.probe_robot(LABEL, url, STUB_EXPECTED, 3.0, tmp_path / "silent", print)
    print("REJECTED:", problems)
    assert any("/scan delivered 0 messages" in problem for problem in problems), problems

    with stub_with_rosbridge(62, 9162, "--bad-step") as url:
        problems = rp.probe_robot(LABEL, url, STUB_EXPECTED, 3.0, tmp_path / "bad_step", print)
    print("REJECTED:", problems)
    assert any("step * height" in problem for problem in problems), problems

    lines = []
    with stub_with_rosbridge(61, 9161) as url:
        problems = rp.probe_robot(LABEL, url, STUB_EXPECTED, 3.0, tmp_path / "good", lines.append)
        with rp.RosbridgeClient(url) as client:
            client.publish("/cmd_vel", "geometry_msgs/msg/Twist",
                           {"linear": {"x": 0.3, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}})
            echoed = client.collect("/ros_data", rp.STRING_TYPE, 5.0, count=4)
            with pytest.raises(rp.RosbridgeError, match="does not exist"):
                client.call_service("/rosapi/no_such_service")
    print("\n".join(lines))
    assert problems == [], problems
    scan = next(line for line in lines if "scan /scan:" in line)
    rate = float(scan.split(" Hz")[0].rsplit(" ", 1)[1])
    assert 8.0 <= rate <= 12.0 and "frame_id 'laser', 360 ranges, 270 finite" in scan
    assert (tmp_path / "good" / "stub_camera_raw.png").is_file()
    assert any(msg["data"] == "153,1,153,1\n" for _, msg in echoed), echoed
    assert not listening(9161) and not listening(9162)
