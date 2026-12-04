"""Integration tests: the emulator on the ROS graph (TASK_ros section 5, tests 1-11).

Needs rclpy (the module is skipped otherwise) and the same RMW in every process: source
scripts/ros_local_env.sh first. Test domains only: cars 81 / 82 / 83 (config order) and control 89. The
config is the real one from emulator_config.build() with those domains put in.

Order matters once: the two tests that start an emulator of their own (the CLI subprocess for test 11, and
run() with a failing thread) come FIRST, before the module's in-process emulator starts in the same
domains. Every later test talks to that in-process emulator through the control client and through probe
nodes (one rclpy context per domain, own node left out of every graph reading). Every wait is a deadline
loop.
"""
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip(
    "rclpy", reason="rclpy is not importable: source scripts/ros_local_env.sh (ROS 2 Jazzy) to run these tests")

from geometry_msgs.msg import Twist  # noqa: E402
from rclpy.context import Context  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.qos import DurabilityPolicy, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Image, LaserScan  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
from std_srvs.srv import Empty  # noqa: E402

import emulator_config  # noqa: E402
from hive_car_emulator import emulator as emulator_module  # noqa: E402
from hive_car_emulator.control_client import EmulatorControl, EmulatorControlError  # noqa: E402
from hive_car_emulator.emulator import MAX_CATCH_UP_S, STEP_DT, Emulator, steps_due  # noqa: E402
from hive_car_emulator.world import World  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CAR_DOMAINS = (81, 82, 83)
CONTROL_DOMAIN = 89
ALWAYS = {"/rosout", "/parameter_events"}
STRING = "std_msgs/msg/String"


# ---------------------------------------------------------------- helpers


def wait_until(condition, timeout_s, what):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out after {timeout_s} s waiting for {what}")


def observe(seconds):
    """Let `seconds` of wall time pass (an observation window, not a wait for a condition)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        time.sleep(0.02)


def make_config():
    config = emulator_config.build(REPO)
    assert len(config["cars"]) == len(CAR_DOMAINS)
    cars = [{**car, "domain_id": domain} for car, domain in zip(config["cars"], CAR_DOMAINS)]
    return {**config, "control_domain_id": CONTROL_DOMAIN, "cars": cars}


def fact(car, key):
    return car["facts"][key]["value"]


def has(car, feature):
    return car["facts"].get(f"{feature}.topic", {}).get("value") is not None


def car_with(config, feature):
    cars = [car for car in config["cars"] if has(car, feature)]
    assert len(cars) == 1, f"expected one car with a {feature}"
    return cars[0]


def debug_topic(car, suffix):
    return next(t for t in fact(car, "drive.debug_topics") if t.rsplit("/", 1)[-1] == suffix)


def served(car):
    """(direction, topic, type, node) of everything the car serves on the graph, from its facts."""
    rows = [("sub", fact(car, "drive.cmd_topic"), fact(car, "drive.cmd_type"), fact(car, "drive.bridge_node"))]
    rows += [("pub", topic, STRING, fact(car, "drive.bridge_node")) for topic in fact(car, "drive.debug_topics")]
    for feature, direction in (("lidar", "pub"), ("camera", "pub"), ("gripper", "sub")):
        if has(car, feature):
            rows.append((direction, fact(car, f"{feature}.topic"), fact(car, f"{feature}.type"),
                         fact(car, f"{feature}.node")))
    if has(car, "depth"):   # B2: the camera node publishes its depth and the depth camera_info
        rows.append(("pub", fact(car, "depth.topic"), fact(car, "depth.type"), fact(car, "depth.node")))
        rows.append(("pub", fact(car, "depth.info_topic"), "sensor_msgs/msg/CameraInfo", fact(car, "depth.node")))
    return rows


def twist(linear_x, angular_z=0.0):
    message = Twist()
    message.linear.x = float(linear_x)
    message.angular.z = float(angular_z)
    return message


def car_truth(ctl, car):
    return ctl.truth()["cars"][car["id"]]


def wait_sim(ctl, t_target):
    """Deadline loop on simulated time from truth."""
    wait_until(lambda: ctl.truth()["t"] >= t_target, max(5.0, 3 * (t_target - ctl.truth()["t"]) + 5.0),
               f"simulated time {t_target:.2f}")


def moved(a, b):
    return math.hypot(b["x"] - a["x"], b["y"] - a["y"])


PWM_153 = {"left_pwm": 153, "left_dir": 1, "right_pwm": 153, "right_dir": 1}
MOTORS_OFF = {"left_pwm": 0, "left_dir": 1, "right_pwm": 0, "right_dir": 1}


class Inbox:
    """Messages of one subscription with their wall-clock receipt time."""

    def __init__(self):
        self.items = []

    def __call__(self, message):
        self.items.append((time.time(), message))

    def __len__(self):
        return len(self.items)

    def messages(self):
        return [message for _, message in self.items]

    def between(self, t0, t1):
        return [message for t, message in self.items if t0 <= t <= t1]


class Probe:
    """A test node in one domain with its own context, spun in a background thread."""

    def __init__(self, domain_id):
        self.context = Context()
        rclpy.init(context=self.context, domain_id=domain_id, args=[])
        self.node = rclpy.create_node(f"probe_{domain_id}_{os.getpid()}", context=self.context,
                                      enable_rosout=False, start_parameter_services=False)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        self._publishers = {}

    def _spin(self):
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    def publisher(self, topic, msg_type):
        key = (topic, msg_type)
        if key not in self._publishers:
            self._publishers[key] = self.node.create_publisher(msg_type, topic, 10)
        publisher = self._publishers[key]
        wait_until(lambda: publisher.get_subscription_count() >= 1, 10, f"a subscriber on {topic}")
        return publisher

    @contextmanager
    def collect(self, topic, msg_type):
        inbox = Inbox()
        subscription = self.node.create_subscription(msg_type, topic, inbox, 10)
        try:
            wait_until(lambda: subscription.get_publisher_count() >= 1, 10, f"a publisher on {topic}")
            yield inbox
        finally:
            self.node.destroy_subscription(subscription)

    def call_service(self, name):
        client = self.node.create_client(Empty, name)
        try:
            assert client.wait_for_service(timeout_sec=10), f"service {name} not available"
            future = client.call_async(Empty.Request())
            wait_until(future.done, 10, f"a response from {name}")
            return future.result()
        finally:
            self.node.destroy_client(client)

    def _endpoints(self, infos):
        own = (self.node.get_namespace(), self.node.get_name())
        return sorted(f"{i.node_namespace.rstrip('/')}/{i.node_name}" for i in infos
                      if (i.node_namespace, i.node_name) != own)

    def graph(self):
        """{topic: (types, publisher nodes, subscriber nodes)}; own node left out."""
        out = {}
        for name, types in self.node.get_topic_names_and_types():
            pubs = self._endpoints(self.node.get_publishers_info_by_topic(name))
            subs = self._endpoints(self.node.get_subscriptions_info_by_topic(name))
            if pubs or subs:
                out[name] = (sorted(types), pubs, subs)
        return out

    def endpoints(self, topic, kind):
        return self.graph().get(topic, ([], [], []))[1 if kind == "pub" else 2]

    def services(self):
        return dict(self.node.get_service_names_and_types())

    def close(self):
        self.executor.shutdown(timeout_sec=5)
        self.node.destroy_node()
        self.context.try_shutdown()
        self.thread.join(timeout=5)


@pytest.fixture(scope="module")
def config():
    return make_config()


def write_config(path, config):
    path.write_text(json.dumps(config, allow_nan=False), encoding="utf-8")
    return path


def source_env():
    parts = [str(REPO / "hive_car_emulator"), os.environ.get("PYTHONPATH", "")]
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in parts if p)}


# ---------------------------------------------------------------- 11 + failure path: own emulators, run FIRST


def test_11_cli_process_starts_answers_and_stops_on_sigterm(tmp_path, config):
    path = write_config(tmp_path / "config.json", config)
    process = subprocess.Popen([sys.executable, "-m", "hive_car_emulator.world", "--config", str(path)],
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=source_env(),
                               cwd=tmp_path)
    lines = []
    reader = threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True)
    reader.start()
    try:
        wait_until(lambda: any("emulated cars up" in line for line in lines) or process.poll() is not None, 60,
                   "the start line")
        assert process.poll() is None, "".join(lines)
        with EmulatorControl(CONTROL_DOMAIN, timeout_s=10.0) as ctl:
            ping = ctl.call("ping")
        assert ping["pid"] == process.pid and ping["cars"] == [car["id"] for car in config["cars"]]
        started = time.monotonic()
        process.send_signal(signal.SIGTERM)
        status = process.wait(timeout=5)
        elapsed = time.monotonic() - started
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
    reader.join(timeout=5)
    output = "".join(lines)
    print(output)
    assert status == 0 and elapsed < 5.0, output
    assert "Traceback" not in output
    start = next(line for line in lines if "emulated cars up" in line)
    package = REPO / "hive_car_emulator" / "hive_car_emulator"
    for part in (f"pid={process.pid}", f"package={package}", "git=", "dirty=",
                 f"rmw={os.environ.get('RMW_IMPLEMENTATION', '')}", f"control_domain={CONTROL_DOMAIN}"):
        assert part in start, (part, start)
    for car in config["cars"]:
        assert f"car {car['id']} domain={car['domain_id']} serves " in start, start
        for direction, topic, _, _ in served(car):
            assert f"{direction}:{topic}" in start, (topic, start)
    assert "hardware" not in start.lower().replace("not hardware", "")


def test_thread_failure_ends_run_with_status_1(tmp_path, config, monkeypatch, capfd):
    path = write_config(tmp_path / "config.json", config)
    real_step, calls = World.step, []

    def failing_step(self, dt):
        calls.append(dt)
        if len(calls) == 50:
            raise RuntimeError("planted failure in the step thread")
        return real_step(self, dt)

    monkeypatch.setattr(World, "step", failing_step)
    started = time.monotonic()
    status = emulator_module.run(["--config", str(path)])
    out, err = capfd.readouterr()
    print(out, err)
    assert status == 1
    assert time.monotonic() - started < 30
    assert "emulated cars up" in out
    assert "thread step failed" in err and "planted failure in the step thread" in err
    assert signal.getsignal(signal.SIGTERM) is not emulator_module._request_stop  # handlers restored


# ---------------------------------------------------------------- refusals before any ROS work


def test_run_refuses_bad_config_files(tmp_path, config, capsys):
    bad_domains = {**config, "cars": [{**car, "domain_id": CAR_DOMAINS[0]} for car in config["cars"]]}
    control_clash = {**config, "control_domain_id": CAR_DOMAINS[1]}
    no_facts = {**config, "cars": [{**config["cars"][0], "facts": {}}] + config["cars"][1:]}
    cases = [
        (tmp_path / "absent.json", "cannot read config"),
        (tmp_path / "broken.json", "is not valid JSON"),
        (write_config(tmp_path / "dup.json", bad_domains), "domain_id 81 is used by more than one"),
        (write_config(tmp_path / "clash.json", control_clash), "control_domain_id 82 is also a car domain"),
        (write_config(tmp_path / "facts.json", no_facts), "is missing"),
    ]
    (tmp_path / "broken.json").write_text("{nope", encoding="utf-8")
    for path, expect in cases:
        assert emulator_module.run(["--config", str(path)]) == 1
        err = capsys.readouterr().err
        print("REJECTED:", err.strip())
        assert expect in err, err
    with pytest.raises(SystemExit) as excinfo:
        emulator_module.run([])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("domain", [-1, 233, True, "81", None])
def test_emulator_refuses_a_bad_domain_id(config, domain):
    with pytest.raises(ValueError, match="domain_id"):
        Emulator({**config, "control_domain_id": domain})


def test_steps_due_catches_up_a_stall_of_a_second_but_never_more_than_two():
    assert steps_due(10.0, 10.0, STEP_DT, MAX_CATCH_UP_S) == (1, pytest.approx(10.01))
    assert steps_due(9.995, 10.0, STEP_DT, MAX_CATCH_UP_S) == (0, 10.0)
    steps, next_due = steps_due(10.05, 10.0, STEP_DT, MAX_CATCH_UP_S)
    assert steps == 6 and next_due == pytest.approx(10.06)
    # a 1.1 s stall of the process (seen on the laptop, 2026-11-22): simulated time keeps the wall clock, as a
    # real car keeps moving while its host stalls; a scan's stamp and the car's motion then agree
    steps, next_due = steps_due(11.1, 10.0, STEP_DT, MAX_CATCH_UP_S)
    assert steps == 111 and next_due == pytest.approx(11.11)
    assert MAX_CATCH_UP_S == 2.0
    steps, next_due = steps_due(13.0, 10.0, STEP_DT, MAX_CATCH_UP_S)  # a 3 s stall
    assert steps == round(MAX_CATCH_UP_S / STEP_DT) and next_due == pytest.approx(13.01)


def test_client_without_emulator_times_out_with_the_contract_message():
    with EmulatorControl(CAR_DOMAINS[0], timeout_s=1.0) as ctl:  # a car domain has no control node
        with pytest.raises(TimeoutError) as excinfo:
            ctl.call("ping")
    assert str(excinfo.value) == ("no reply from the emulator control channel in domain 81: "
                                  "is the emulator running?")


# ---------------------------------------------------------------- the in-process emulator


@pytest.fixture(scope="module")
def emulator(config):
    emu = Emulator(config, seed=11)
    emu.start()
    yield emu
    emu.stop()
    assert emu.failure is None, emu.failure


@pytest.fixture(scope="module")
def ctl(emulator):
    with EmulatorControl(CONTROL_DOMAIN, timeout_s=10.0) as client:
        client.call("ping")
        yield client


@pytest.fixture(scope="module")
def probes(emulator):
    started = {domain: Probe(domain) for domain in CAR_DOMAINS + (CONTROL_DOMAIN,)}
    yield started
    for probe in started.values():
        probe.close()


def test_1_each_car_serves_its_topics_in_its_own_domain_only(config, emulator, ctl, probes):
    ctl.call("reset")
    for car in config["cars"]:
        probe, rows = probes[car["domain_id"]], served(car)
        wait_until(lambda: {topic for _, topic, _, _ in rows} <= set(probe.graph()), 15, f"{car['id']} topics")
        graph = probe.graph()
        assert set(graph) == {topic for _, topic, _, _ in rows} | ALWAYS, (car["id"], sorted(graph))
        for direction, topic, msg_type, node in rows:
            types, pubs, subs = graph[topic]
            assert types == [msg_type], (topic, types)
            assert (pubs if direction == "pub" else subs) == [f"/{node}"], (topic, pubs, subs)
            assert (subs if direction == "pub" else pubs) == [], (topic, pubs, subs)
            infos = (probe.node.get_publishers_info_by_topic(topic) if direction == "pub"
                     else probe.node.get_subscriptions_info_by_topic(topic))
            for info in (i for i in infos if i.node_name == node):
                assert info.qos_profile.reliability == ReliabilityPolicy.RELIABLE
                assert info.qos_profile.durability == DurabilityPolicy.VOLATILE
        # Every node of the car logs to /rosout in the car's own domain, the same-named bridge nodes included.
        assert set(graph["/rosout"][1]) == {f"/{node}" for _, _, _, node in rows}, (car["id"], graph["/rosout"])
        for info in probe.node.get_publishers_info_by_topic("/rosout"):  # with the QoS rcl gives a rosout publisher
            assert info.qos_profile.reliability == ReliabilityPolicy.RELIABLE
            assert info.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
        services = probe.services()
        for name in (fact(car, "lidar.services") if has(car, "lidar") else []):
            assert services.get(name) == ["std_srvs/srv/Empty"], (name, services.get(name))
    for car in config["cars"]:
        own = {topic for _, topic, _, _ in served(car)}
        for other in config["cars"]:
            if other is not car:
                foreign = set(probes[other["domain_id"]].graph())
                assert not (own - {fact(car, "drive.cmd_topic")}) & foreign, (car["id"], other["id"])
                if has(car, "lidar") and not has(other, "lidar"):
                    assert not set(fact(car, "lidar.services")) & set(probes[other["domain_id"]].services())
        assert not {"/emu/request", "/emu/reply", "/emu/truth"} & set(probes[car["domain_id"]].graph())
    control_graph = probes[CONTROL_DOMAIN].graph()
    assert {"/emu/request", "/emu/reply", "/emu/truth"} <= set(control_graph)
    assert not set(control_graph) - {"/emu/request", "/emu/reply", "/emu/truth"} - ALWAYS


def test_2_one_command_drives_until_a_zero_twist(config, ctl, probes):
    car = car_with(config, "lidar")
    probe = probes[car["domain_id"]]
    ctl.call("reset")
    with probe.collect(debug_topic(car, "ros_data"), String) as ros, \
            probe.collect(debug_topic(car, "esp_data"), String) as esp:
        publisher = probe.publisher(fact(car, "drive.cmd_topic"), Twist)
        publisher.publish(twist(0.3))
        wait_until(lambda: len(ros) == 1, 5, "/ros_data of the first command")
        assert ros.messages()[0].data == "153,1,153,1\n"
        wait_sim(ctl, ctl.truth()["t"] + 3.0)
        a = car_truth(ctl, car)
        wait_sim(ctl, ctl.truth()["t"] + 0.3)
        b = car_truth(ctl, car)
        assert a["wheel_cmd"] == PWM_153 and a["v_left"] > 0.1 and a["v_right"] > 0.1
        assert moved(a, b) > 0.03, (a, b)  # still driving 3 s after the only command
        assert len(esp) == 0  # the first command gave no /esp_data
        publisher.publish(twist(0.0))
        wait_until(lambda: len(ros) == 2 and len(esp) == 1, 5, "/ros_data and /esp_data of the second command")
        assert ros.messages()[1].data == "0,1,0,1\n"
        assert esp.messages()[0].data == "OK"
    wait_sim(ctl, ctl.truth()["t"] + 1.5)
    c = car_truth(ctl, car)
    wait_sim(ctl, ctl.truth()["t"] + 0.5)
    d = car_truth(ctl, car)
    assert c["wheel_cmd"] == MOTORS_OFF and abs(c["v_left"]) < 1e-3 and abs(c["v_right"]) < 1e-3
    assert moved(c, d) < 1e-4  # the emulated first-order lag decays towards zero and never reaches it exactly
    assert ctl.truth()["bridges"][car["id"]] == {"alive": True, "commands": 2}


def test_3_a_command_below_pwm_start_does_not_move_the_car(config, ctl, probes):
    car = car_with(config, "camera")
    ctl.call("reset")
    start = car_truth(ctl, car)
    probes[car["domain_id"]].publisher(fact(car, "drive.cmd_topic"), Twist).publish(twist(0.05))
    wait_until(lambda: ctl.truth()["bridges"][car["id"]]["commands"] == 1, 5, "the command to be acted on")
    t0 = ctl.truth()["t"]
    wait_sim(ctl, t0 + 2.0)
    now = car_truth(ctl, car)
    assert now["wheel_cmd"] == {"left_pwm": 25, "left_dir": 1, "right_pwm": 25, "right_dir": 1}
    assert (now["x"], now["y"], now["yaw"]) == (start["x"], start["y"], start["yaw"])
    ctl.call("reset")


def test_4_link_drop_ignores_commands_and_the_car_keeps_driving(config, ctl, probes):
    car = car_with(config, "lidar")
    probe = probes[car["domain_id"]]
    ctl.call("reset")
    publisher = probe.publisher(fact(car, "drive.cmd_topic"), Twist)
    with probe.collect(debug_topic(car, "ros_data"), String) as ros:
        publisher.publish(twist(0.3))
        wait_until(lambda: car_truth(ctl, car)["wheel_cmd"] == PWM_153, 5, "PWM 153")
        until = ctl.call("fault", name="link_drop", car=car["id"], duration_s=2.0)["until"]
        publisher.publish(twist(0.0))
        wait_sim(ctl, ctl.truth()["t"] + 0.5)
        during = ctl.truth()
        assert during["cars"][car["id"]]["wheel_cmd"] == PWM_153
        assert during["bridges"][car["id"]]["commands"] == 1  # the zero Twist was not acted on
        assert len(ros) == 1
        assert [f["name"] for f in during["faults"]] == ["link_drop"]
        wait_sim(ctl, until + 0.2)
        after = car_truth(ctl, car)
        assert after["wheel_cmd"] == PWM_153 and after["v_left"] > 0.1  # the drop ended, the car still drives
        assert ctl.truth()["faults"] == []
        publisher.publish(twist(0.0))
        wait_until(lambda: car_truth(ctl, car)["wheel_cmd"] == MOTORS_OFF, 5, "the stop after the drop")
    assert ctl.truth()["bridges"][car["id"]]["commands"] == 2
    ctl.call("reset")


def test_5_nan_kills_the_bridge_and_reset_brings_it_back(config, ctl, probes):
    car = car_with(config, "lidar")
    probe = probes[car["domain_id"]]
    cmd, bridge = fact(car, "drive.cmd_topic"), f"/{fact(car, 'drive.bridge_node')}"
    ctl.call("reset")
    publisher = probe.publisher(cmd, Twist)
    publisher.publish(twist(0.3))
    wait_until(lambda: car_truth(ctl, car)["wheel_cmd"] == PWM_153, 5, "PWM 153")
    publisher.publish(twist(math.nan))
    wait_until(lambda: probe.endpoints(cmd, "sub") == [], 10, "the /cmd_vel subscriber to disappear")
    assert ctl.truth()["bridges"][car["id"]] == {"alive": False, "commands": 1}
    for topic in fact(car, "drive.debug_topics"):
        wait_until(lambda: probe.endpoints(topic, "pub") == [], 10, f"the {topic} publisher to disappear")
    t0 = ctl.truth()["t"]
    wait_sim(ctl, t0 + 1.0)
    held = car_truth(ctl, car)
    assert held["wheel_cmd"] == PWM_153 and held["v_left"] > 0.1  # the car keeps its last command
    ctl.call("reset")
    wait_until(lambda: probe.endpoints(cmd, "sub") == [bridge], 10, "the bridge subscriber to come back")
    for topic in fact(car, "drive.debug_topics"):
        wait_until(lambda: probe.endpoints(topic, "pub") == [bridge], 10, f"the {topic} publisher to come back")
    assert ctl.truth()["bridges"][car["id"]] == {"alive": True, "commands": 0}
    with probe.collect(debug_topic(car, "ros_data"), String) as ros, \
            probe.collect(debug_topic(car, "esp_data"), String) as esp:
        probe.publisher(cmd, Twist).publish(twist(0.3))
        wait_until(lambda: len(ros) == 1, 5, "/ros_data after the reset")
        observe(0.5)
        assert len(esp) == 0  # the reply queue was emptied by the reset
        probe.publisher(cmd, Twist).publish(twist(0.0))
        wait_until(lambda: len(esp) == 1, 5, "/esp_data of the second command")
    ctl.call("reset")


def test_6_scan_rate_geometry_stale_and_motor_services(config, ctl, probes):
    car = car_with(config, "lidar")
    probe = probes[car["domain_id"]]
    ctl.call("reset")
    beams, a_min, a_max = fact(car, "lidar.beams"), fact(car, "lidar.angle_min_rad"), fact(car, "lidar.angle_max_rad")
    rate, scan_time = fact(car, "lidar.rate_hz"), 1.0 / fact(car, "lidar.rate_hz")
    stop, start = (next(s for s in fact(car, "lidar.services") if s.endswith(suffix))
                   for suffix in ("stop_motor", "start_motor"))
    with probe.collect(fact(car, "lidar.topic"), LaserScan) as scans:
        observe(5.0)
        times = [t for t, _ in scans.items]
        measured = (len(times) - 1) / (times[-1] - times[0])
        print(f"/scan: {len(times)} messages, {measured:.2f} Hz (lidar.rate_hz {rate})")
        assert abs(measured - rate) <= 0.15 * rate
        for received, scan in scans.items:
            assert scan.header.frame_id == fact(car, "lidar.frame_id")
            assert len(scan.ranges) == beams and len(scan.intensities) == beams
            assert scan.angle_min == pytest.approx(a_min, rel=1e-6)
            assert scan.angle_max == pytest.approx(a_max, rel=1e-6)
            assert scan.angle_increment == pytest.approx((a_max - a_min) / (beams - 1), rel=1e-6)
            assert scan.scan_time == pytest.approx(scan_time, rel=1e-6)
            stamp = scan.header.stamp.sec + scan.header.stamp.nanosec * 1e-9
            assert 0.9 * scan_time < received - stamp < scan_time + 0.25  # stamped at the start of the revolution
        ranges = np.array(scans.messages()[-1].ranges)
        assert np.isinf(ranges).any() and np.isfinite(ranges).any()

        called = time.time()
        ctl.call("fault", name="scan_stale", duration_s=2.0)
        wait_until(lambda: scans.between(called + 2.3, time.time()), 5, "scans after scan_stale")
        assert scans.between(called + 0.2, called + 1.7) == []  # silent for at least 1.5 s

        probe.call_service(stop)
        stopped = time.time()
        assert ctl.truth()["lidar_motors"] == {car["id"]: False}
        observe(1.5)
        assert scans.between(stopped + 0.2, time.time()) == []
        probe.call_service(start)
        started = time.time()
        wait_until(lambda: scans.between(started, time.time()), 5, "scans after start_motor")
        assert ctl.truth()["lidar_motors"] == {car["id"]: True}


def black(image):
    return not np.frombuffer(image.data, dtype=np.uint8).any()


def test_7_camera_frames_and_blackout(config, ctl, probes):
    car = car_with(config, "camera")
    probe = probes[car["domain_id"]]
    ctl.call("reset")
    width, height = fact(car, "camera.width"), fact(car, "camera.height")
    with probe.collect(fact(car, "camera.topic"), Image) as frames:
        wait_until(lambda: len(frames) >= 1, 10, "a camera frame")
        image = frames.messages()[0]
        assert (image.width, image.height, image.encoding) == (width, height, fact(car, "camera.encoding"))
        assert image.is_bigendian == 0 and image.step == 3 * width
        assert len(image.data) == width * height * 3
        assert image.header.frame_id == fact(car, "camera.frame_id")
        assert not black(image)
        called = time.time()
        ctl.call("fault", name="camera_blackout", duration_s=2.0)
        wait_until(lambda: [f for f in frames.between(called + 2.3, time.time()) if not black(f)], 5,
                   "normal frames after the blackout")
        during = frames.between(called + 0.3, called + 1.7)
        assert len(during) >= 4, len(during)  # the usual rate goes on
        assert all(black(f) for f in during)
        assert all(len(f.data) == width * height * 3 for f in during)


def test_8_gripper_holds_a_block_and_publishes_no_state(config, ctl, probes):
    car = car_with(config, "gripper")
    probe = probes[car["domain_id"]]
    ctl.call("reset")
    block_id, block = sorted(ctl.truth()["blocks"].items())[0]
    jaw_x = (fact(car, "gripper.jaw_x_min_m") + fact(car, "gripper.jaw_x_max_m")) / 2
    ctl.call("set_pose", car=car["id"], x=block["x"] - jaw_x, y=block["y"], yaw=0.0)
    cmd = probe.publisher(fact(car, "drive.cmd_topic"), Twist)
    jaws = probe.publisher(fact(car, "gripper.topic"), Bool)
    open_value = fact(car, "gripper.open_value")

    jaws.publish(Bool(data=not open_value))
    wait_until(lambda: car_truth(ctl, car)["gripper"]["holding"] == block_id, 5, "the block to be held")
    before = ctl.truth()
    cmd.publish(twist(0.3))
    wait_until(lambda: moved(before["cars"][car["id"]], car_truth(ctl, car)) > 0.1, 10, "the car to move 10 cm")
    cmd.publish(twist(0.0))
    wait_until(lambda: abs(car_truth(ctl, car)["v_left"]) < 1e-4, 5, "the car to stop")
    after = ctl.truth()
    for t in (before, after):
        c, b = t["cars"][car["id"]], t["blocks"][block_id]
        t["offset"] = (math.cos(c["yaw"]) * (b["x"] - c["x"]) + math.sin(c["yaw"]) * (b["y"] - c["y"]),
                       -math.sin(c["yaw"]) * (b["x"] - c["x"]) + math.cos(c["yaw"]) * (b["y"] - c["y"]))
    assert after["blocks"][block_id]["held_by"] == car["id"]
    assert math.dist(before["offset"], after["offset"]) < 1e-3  # the block moved with the car
    assert moved(before["blocks"][block_id], after["blocks"][block_id]) > 0.1

    jaws.publish(Bool(data=open_value))
    wait_until(lambda: car_truth(ctl, car)["gripper"]["holding"] is None, 5, "the block to be released")
    released = ctl.truth()
    cmd.publish(twist(-0.3))  # back away: driving on forward would push the free block
    wait_until(lambda: moved(released["cars"][car["id"]], car_truth(ctl, car)) > 0.1, 10, "the car to back off")
    cmd.publish(twist(0.0))
    left = ctl.truth()
    assert left["blocks"][block_id]["held_by"] is None
    assert moved(released["blocks"][block_id], left["blocks"][block_id]) < 1e-3

    published = {topic for topic, (_, pubs, _) in probe.graph().items() if pubs}
    allowed = {topic for direction, topic, _, _ in served(car) if direction == "pub"} | ALWAYS
    assert published <= allowed, published
    assert probe.endpoints(fact(car, "gripper.topic"), "pub") == []
    ctl.call("reset")


def test_8b_gripper_stuck_ignores_open_and_close_until_it_ends(config, ctl, probes):
    car = car_with(config, "gripper")
    probe = probes[car["domain_id"]]
    ctl.call("reset")
    block_id, block = sorted(ctl.truth()["blocks"].items())[0]
    jaw_x = (fact(car, "gripper.jaw_x_min_m") + fact(car, "gripper.jaw_x_max_m")) / 2
    ctl.call("set_pose", car=car["id"], x=block["x"] - jaw_x, y=block["y"], yaw=0.0)
    jaws = probe.publisher(fact(car, "gripper.topic"), Bool)
    open_value = fact(car, "gripper.open_value")
    settle = fact(car, "gripper.actuation_s") + 0.5

    jaws.publish(Bool(data=not open_value))   # the link works: an unfaulted close holds the block
    wait_until(lambda: car_truth(ctl, car)["gripper"]["holding"] == block_id, 5, "the block to be held")

    ctl.call("fault", name="gripper_stuck", car=car["id"], duration_s=60.0)
    jaws.publish(Bool(data=open_value))
    wait_sim(ctl, ctl.truth()["t"] + settle)
    stuck = car_truth(ctl, car)["gripper"]
    assert stuck == {"open": False, "target_open": False, "holding": block_id}   # the open was dropped
    assert ctl.truth()["blocks"][block_id]["held_by"] == car["id"]

    ctl.call("clear_faults")
    jaws.publish(Bool(data=open_value))
    wait_until(lambda: car_truth(ctl, car)["gripper"]["holding"] is None, 5, "the block to be released")

    ctl.call("fault", name="gripper_stuck", car=car["id"], duration_s=60.0)
    jaws.publish(Bool(data=not open_value))
    wait_sim(ctl, ctl.truth()["t"] + settle)
    assert car_truth(ctl, car)["gripper"] == {"open": True, "target_open": True, "holding": None}
    assert ctl.truth()["blocks"][block_id]["held_by"] is None   # the close was dropped: the block in the jaws is free
    ctl.call("reset")


def test_9_manual_publisher_appears_drives_and_goes(config, ctl, probes):
    car = car_with(config, "camera")
    probe = probes[car["domain_id"]]
    topic = fact(car, "drive.cmd_topic")
    ctl.call("reset")
    baseline, count = probe.endpoints(topic, "pub"), probe.node.count_publishers(topic)
    ctl.call("fault", name="manual_publisher", car=car["id"], twist={"linear_x": 0.3, "angular_z": 0.0})
    wait_until(lambda: len(probe.endpoints(topic, "pub")) == len(baseline) + 1, 10, "the manual publisher")
    assert probe.node.count_publishers(topic) == count + 1
    (new,) = set(probe.endpoints(topic, "pub")) - set(baseline)
    assert re.fullmatch(r"/_ros2cli_\d+", new), new
    wait_until(lambda: car_truth(ctl, car)["wheel_cmd"] == PWM_153, 5, "the manual twist to drive the car")
    assert ctl.truth()["bridges"][car["id"]]["commands"] == 1
    ctl.call("clear_faults")
    wait_until(lambda: probe.endpoints(topic, "pub") == baseline, 10, "the manual publisher to go")
    assert probe.node.count_publishers(topic) == count
    ctl.call("reset")


def test_10_refusals_arrive_as_ok_false_and_the_emulator_keeps_running(config, emulator, ctl, probes):
    camera = car_with(config, "camera")
    bad = [
        (("jump",), {}, "unknown op 'jump'"),
        (("set_pose",), {"car": "tank_07", "x": 1.0, "y": 1.0, "yaw": 0.0}, "unknown car id 'tank_07'"),
        (("fault",), {"name": "brownout"}, "unknown fault 'brownout'"),
        (("fault",), {"name": "scan_stale", "duration_s": 1.0, "car": camera["id"]}, "has no lidar"),
        (("remove_block",), {"block_id": "nothing_here"}, "unknown block id"),
        (("add_obstacle",), {"obstacle": {"id": "x", "shape": "cylinder", "center": [9.0, 9.0], "radius_m": 0.1,
                                          "height_m": 0.1}}, "outside of the arena boundary"),
    ]
    for (op,), arguments, expect in bad:
        with pytest.raises(EmulatorControlError) as excinfo:
            ctl.call(op, **arguments)
        print("REJECTED:", excinfo.value)
        assert expect in str(excinfo.value)
    probe = probes[CONTROL_DOMAIN]
    with probe.collect("/emu/reply", String) as replies:
        probe.publisher("/emu/request", String).publish(String(data="not json"))
        wait_until(lambda: any(json.loads(r.data)["id"] is None for r in replies.messages()), 5, "the reply")
    reply = next(json.loads(r.data) for r in replies.messages() if json.loads(r.data)["id"] is None)
    print("REJECTED:", reply)
    assert reply["ok"] is False and "not valid JSON" in reply["error"]
    assert ctl.call("ping")["cars"] == [car["id"] for car in config["cars"]]
    assert emulator.failure is None


def test_client_stream_yields_each_sample_as_it_arrives(ctl):
    # Regression (2026-11-23, A6 e and f): watch() returned its samples only after the whole duration, so
    # `emu_ctl.py watch` printed nothing until then and scripts/a6_probe.py watch (which stamps each line with the
    # wall time it arrives and stops the child at its own end) recorded no truth at all
    start = time.monotonic()
    samples = ctl.stream(5.0, 10.0)
    first, second = next(samples), next(samples)
    took = time.monotonic() - start
    samples.close()
    print(f"first two samples of a 5 s stream after {took:.2f} s: t {first['t']:.2f}, {second['t']:.2f}")
    assert took < 2.0 and 0.09 <= second["t"] - first["t"] < 1.0
    assert len(ctl.watch(0.5, 10.0)) >= 3  # a closed stream leaves the client usable


def test_client_watch_truth_and_argument_checks(config, ctl):
    samples = ctl.watch(1.0, 10.0)
    assert 6 <= len(samples) <= 12, len(samples)
    ts = [s["t"] for s in samples]
    assert ts == sorted(ts) and all(b - a >= 0.09 for a, b in zip(ts, ts[1:]))
    assert {"faults", "bridges", "lidar_motors", "wall_time", "cars"} <= set(samples[0])
    assert set(ctl.truth()["cars"]) == {car["id"] for car in config["cars"]}
    with pytest.raises(ValueError, match="hz"):
        ctl.watch(1.0, 50.0)
    with pytest.raises(ValueError, match="hz"):
        ctl.stream(1.0, 50.0)  # refused at the call, before the first sample is asked for
    with pytest.raises(ValueError, match="'id'"):
        ctl.call("ping", id="mine")
