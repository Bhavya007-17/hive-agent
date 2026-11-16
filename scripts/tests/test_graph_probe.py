"""Tests for scripts/graph_probe.py: the topics of one ROS domain, seen from a node of its own.

The formatting and the own-node filter are pure and tested without ROS. The integration test is the
positive control the tool's docstring asks for: the spike's topic is listed in the spike's domain before
an empty answer from the neighbouring domain is believed. Test domains 82 / 83 only.
"""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import graph_probe
from graph_probe import TopicRow

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "graph_probe.py"
OWN = ("/", "graph_probe_1")

TOPICS = [("/scan", ["sensor_msgs/msg/LaserScan"]), ("/cmd_vel", ["geometry_msgs/msg/Twist"]),
          ("/parameter_events", ["rcl_interfaces/msg/ParameterEvent"])]
PUBLISHERS = {"/scan": [("/", "sllidar_node")], "/parameter_events": [OWN], "/cmd_vel": [("/", "_ros2cli_7")]}
SUBSCRIBERS = {"/cmd_vel": [("/", "motor_commands"), ("/ns", "guard")], "/parameter_events": [OWN]}


def test_rows_leave_out_the_probe_and_topics_only_the_probe_is_on():
    rows = graph_probe.rows_from_graph(TOPICS, PUBLISHERS, SUBSCRIBERS, OWN)
    assert rows == [
        TopicRow("/cmd_vel", ("geometry_msgs/msg/Twist",), ("/_ros2cli_7",), ("/motor_commands", "/ns/guard")),
        TopicRow("/scan", ("sensor_msgs/msg/LaserScan",), ("/sllidar_node",), ()),
    ]


def test_rows_keep_another_node_on_a_topic_the_probe_is_on_too():
    publishers = {**PUBLISHERS, "/parameter_events": [OWN, ("/", "motor_commands")]}
    rows = graph_probe.rows_from_graph(TOPICS, publishers, SUBSCRIBERS, OWN)
    assert [row.name for row in rows] == ["/cmd_vel", "/parameter_events", "/scan"]
    assert rows[1].publishers == ("/motor_commands",) and rows[1].subscribers == ()


def test_format_row_and_report():
    rows = graph_probe.rows_from_graph(TOPICS, PUBLISHERS, SUBSCRIBERS, OWN)
    lines = graph_probe.format_report(92, 2.0, rows)
    assert lines[0].startswith("# graph_probe: domain 92: 2 topics with endpoints after 2 s")
    assert lines[1:] == [
        "/cmd_vel [geometry_msgs/msg/Twist] pubs=1 subs=2 pub_nodes=/_ros2cli_7 sub_nodes=/motor_commands,/ns/guard",
        "/scan [sensor_msgs/msg/LaserScan] pubs=1 subs=0 pub_nodes=/sllidar_node sub_nodes=-",
    ]
    assert graph_probe.format_report(93, 0.5, [])[1:] == []


def test_main_prints_the_report_and_exits_0_even_when_empty(capsys):
    assert graph_probe.main(["93", "--wait", "0"], probe_domain=lambda domain, wait: []) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 and out[0].startswith("# graph_probe: domain 93: 0 topics")


def test_main_exits_2_when_the_query_cannot_run(capsys):
    def broken(domain, wait):
        raise RuntimeError("rmw could not create a participant")

    assert graph_probe.main(["93"], probe_domain=broken) == 2
    captured = capsys.readouterr()
    print("REJECTED:", captured.err.strip())
    assert captured.out == ""  # an error never reads as an empty graph
    assert "cannot query domain 93: RuntimeError: rmw could not create a participant" in captured.err


@pytest.mark.parametrize("argv", [[], ["ninety"], ["233"], ["-1"], ["92", "--wait", "soon"], ["92", "--wait", "61"]])
def test_usage_errors_exit_2(argv):
    with pytest.raises(SystemExit) as excinfo:
        graph_probe.main(argv, probe_domain=lambda domain, wait: [])
    assert excinfo.value.code == 2


def run_probe(domain):
    return subprocess.run([sys.executable, str(SCRIPT), str(domain), "--wait", "3"], capture_output=True, text=True,
                          timeout=60)


def test_positive_control_the_spike_topic_is_listed_in_its_domain_only():
    pytest.importorskip("rclpy", reason="rclpy is not importable: source scripts/ros_local_env.sh to run this test")
    spike = subprocess.Popen([sys.executable, str(REPO / "scripts" / "spike_domains.py"), "40", "82"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        assert "spike: pid" in spike.stdout.readline()
        deadline = time.monotonic() + 30
        seen = run_probe(82)
        while "/spike_ctx_0 " not in seen.stdout and time.monotonic() < deadline:
            seen = run_probe(82)
        other = run_probe(83)
    finally:
        spike.send_signal(signal.SIGTERM)
        spike.wait(timeout=10)
    print(seen.stdout, other.stdout, sep="")
    assert seen.returncode == 0 and other.returncode == 0, seen.stderr + other.stderr
    line = next(row for row in seen.stdout.splitlines() if row.startswith("/spike_ctx_0 "))
    assert line == "/spike_ctx_0 [std_msgs/msg/String] pubs=1 subs=0 pub_nodes=/spike_ctx_0 sub_nodes=-"
    assert "/spike_ctx_0" not in other.stdout  # believed only because the same command just listed it in 82


def test_script_is_executable():
    assert os.access(SCRIPT, os.X_OK)
