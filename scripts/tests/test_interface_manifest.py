"""Tests for scripts/interface_manifest.py: a robot's ROS interface as a diffable document.

Falsification first: the refusals (an emulated capture filed as observed and the reverse, an empty graph, a
placeholder robot) and every kind of difference `diff` must report are shown before a capture is accepted
and two equal documents compare as the same. The graph -> document and document diff functions are pure;
one integration test captures scripts/tests/stub_car.py in test domain 61.
"""
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import interface_manifest as im

REPO = Path(__file__).resolve().parents[2]
STUB = REPO / "scripts" / "tests" / "stub_car.py"
OWN = "/interface_manifest_1"
RELIABLE = {"reliability": "reliable", "durability": "volatile"}

DESKTOP_FLEET = """\
schema: hive.fleet.v1
profile: desktop
hive_domain_id: 77
emulator_control_domain_id: 99
robots:
  - {id: lidar_01, ip: 192.168.1.52, domain_id: 92, rosbridge_port: 9092, emulated: false}
  - {id: camera_01, ip: null, domain_id: 91, rosbridge_port: 9091, emulated: false, placeholder: true}
"""


def endpoint(node, **qos):
    return {"node": node, **RELIABLE, **qos}


def graph():
    """A lidar car's graph as _read_graph returns it, with everything that must be left out mixed in."""
    return {
        "nodes": ["/sllidar_node", "/motor_commands", OWN, "/rosapi", "/rosbridge_websocket", "/_ros2cli_daemon_92",
                  "/sllidar_node"],
        "topics": {
            "/scan": {"types": ["sensor_msgs/msg/LaserScan"], "publishers": [endpoint("/sllidar_node")],
                      "subscribers": [endpoint(OWN, reliability="best_effort"), endpoint("/rosbridge_websocket")]},
            "/cmd_vel": {"types": ["geometry_msgs/msg/Twist"], "publishers": [],
                         "subscribers": [endpoint("/motor_commands"), endpoint("/motor_commands")]},
            "/ros_data": {"types": ["std_msgs/msg/String"], "publishers": [endpoint("/motor_commands")],
                          "subscribers": []},
            "/client_count": {"types": ["std_msgs/msg/Int32"], "publishers": [endpoint("/rosbridge_websocket")],
                              "subscribers": []},
            "/fibonacci/_action/status": {"types": ["action_msgs/msg/GoalStatusArray"],
                                          "publishers": [endpoint("/sllidar_node")], "subscribers": []},
            "/parameter_events": {"types": ["rcl_interfaces/msg/ParameterEvent"],
                                  "publishers": [endpoint(OWN), endpoint("/sllidar_node"),
                                                 endpoint("/_NODE_NAME_UNKNOWN_")],
                                  "subscribers": []},
        },
        "services": [
            {"name": "/stop_motor", "type": "std_srvs/srv/Empty", "node": "/sllidar_node"},
            {"name": "/start_motor", "type": "std_srvs/srv/Empty", "node": "/sllidar_node"},
            {"name": "/start_motor", "type": "std_srvs/srv/Empty", "node": "/sllidar_node"},
            {"name": "/sllidar_node/get_parameters", "type": "rcl_interfaces/srv/GetParameters", "node": "/sllidar_node"},
            {"name": "/sllidar_node/get_type_description", "type": "type_description_interfaces/srv/GetTypeDescription",
             "node": "/sllidar_node"},
            {"name": "/rosapi/topics", "type": "rosapi_msgs/srv/Topics", "node": "/rosapi"},
            {"name": "/fibonacci/_action/send_goal", "type": "x/action/Fibonacci_SendGoal", "node": "/sllidar_node"},
        ],
    }


def view():
    return im.car_view(graph(), OWN, im.DEFAULT_IGNORED_NODES)


STATS = {
    "/scan": {"rate_hz": 7.2, "frame_id": "laser", "sample": {"beams": 360, "angle_min": -3.1416, "angle_max": 3.1416,
                                                             "range_min": 0.15, "range_max": 12.0, "inf_fraction": 0.26}},
    "/ros_data": {"rate_hz": None, "frame_id": None, "sample": {"length_of_last": 12}},
}


def meta(**changes):
    return {"robot_id": "lidar_01", "evidence": "emulated", "profile": "laptop", "domain_id": 92,
            "captured_at": "2026-11-16T01:02:03Z", "seconds": 6.0, "rmw": "rmw_cyclonedds_cpp",
            "ignored_nodes": im.DEFAULT_IGNORED_NODES, "notes": [], **changes}


def document(**changes):
    return im.build_document(meta(**changes), view(), STATS)


# ---------------------------------------------------------------- refusals: evidence classes stay distinct


@pytest.mark.parametrize("evidence, path", [
    ("emulated", "knowledge/observed/lidar_01.json"),
    ("emulated", "/tmp/copy/knowledge/observed/deep/lidar_01.json"),
    ("observed", "knowledge/emulated/lidar_01.json"),
])
def test_a_capture_is_never_filed_under_the_other_evidence_class(evidence, path):
    with pytest.raises(im.ManifestError) as excinfo:
        im.check_out_path(evidence, path)
    print("REJECTED:", excinfo.value)
    assert f"an {evidence} capture must not be written under knowledge/" in str(excinfo.value)


@pytest.mark.parametrize("evidence, path", [
    ("emulated", "knowledge/emulated/lidar_01.json"),
    ("observed", "knowledge/observed/lidar_01.json"),
    ("emulated", "runs/selfcheck/a0e/lidar_01.json"),
    ("observed", "/tmp/observed_notes/emulated.json"),
])
def test_paths_of_the_own_class_or_outside_knowledge_are_fine(evidence, path):
    im.check_out_path(evidence, path)


def test_document_refuses_an_unknown_evidence_class():
    with pytest.raises(im.ManifestError, match="evidence must be one of"):
        im.build_document(meta(evidence="hardware"), view(), STATS)


def make_root(tmp_path, profile="laptop"):
    shutil.copy(REPO / "fleet.laptop.yaml", tmp_path / "fleet.laptop.yaml")
    (tmp_path / "fleet.desktop.yaml").write_text(DESKTOP_FLEET, encoding="utf-8")
    return tmp_path, {"HIVE_FLEET": profile}


def healthy(domain_id, seconds, discovery_s, ignored):
    return im.car_view(graph(), OWN, ignored), STATS, "rmw_cyclonedds_cpp", []


def empty(domain_id, seconds, discovery_s, ignored):
    return {"nodes": [], "topics": {}, "services": []}, {}, "rmw_cyclonedds_cpp", []


def must_not_capture(*_):
    raise AssertionError("the graph was captured although the request should have been refused first")


def run_capture(tmp_path, argv, profile="laptop", capture_graph=healthy):
    root, environ = make_root(tmp_path, profile)
    status = im.main(["capture", "--root", str(root)] + argv, environ=environ, capture_graph=capture_graph)
    return status, root, environ


def test_capture_refuses_to_file_an_emulated_robot_as_observed(tmp_path, capsys):
    target = tmp_path / "knowledge" / "observed" / "lidar_01.json"
    status, _, _ = run_capture(tmp_path, ["lidar_01", "--out", str(target)], capture_graph=must_not_capture)
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert status == 1 and "an emulated capture must not be written under knowledge/observed/" in err
    assert not target.exists()


def test_capture_refuses_to_file_a_real_robot_as_emulated(tmp_path, capsys):
    target = tmp_path / "knowledge" / "emulated" / "lidar_01.json"
    status, _, _ = run_capture(tmp_path, ["lidar_01", "--out", str(target)], profile="desktop",
                               capture_graph=must_not_capture)
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert status == 1 and "an observed capture must not be written under knowledge/emulated/" in err
    assert not target.exists()


def test_capture_refuses_an_empty_graph_and_writes_nothing(tmp_path, capsys):
    status, root, _ = run_capture(tmp_path, ["lidar_01"], capture_graph=empty)
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert status == 1 and "no node found in ROS domain 43 for lidar_01 (emulated)" in err
    assert "is the robot (its emulator) running?" in err
    assert not (root / "knowledge").exists()


@pytest.mark.parametrize("robot, profile, expect", [
    ("camera_01", "desktop", "is a placeholder"),
    ("tank_07", "laptop", "unknown robot id 'tank_07'"),
])
def test_capture_refuses_a_placeholder_and_an_unknown_robot(tmp_path, capsys, robot, profile, expect):
    status, _, _ = run_capture(tmp_path, [robot], profile=profile, capture_graph=must_not_capture)
    err = capsys.readouterr().err
    print("REJECTED:", err.strip())
    assert status == 1 and expect in err


@pytest.mark.parametrize("argv", [["capture"], ["capture", "lidar_01", "--seconds", "0"], ["diff", "a.json"], ["scan"]])
def test_usage_errors_exit_2(argv):
    with pytest.raises(SystemExit) as excinfo:
        im.main(argv, environ={"HIVE_FLEET": "laptop"}, capture_graph=must_not_capture)
    assert excinfo.value.code == 2


# ---------------------------------------------------------------- graph -> car view -> document


def test_car_view_leaves_out_the_probe_hidden_names_ignored_nodes_and_plumbing():
    car = view()
    assert car["nodes"] == ["/motor_commands", "/sllidar_node"]
    assert list(car["topics"]) == ["/cmd_vel", "/parameter_events", "/ros_data", "/scan"]
    assert car["topics"]["/scan"] == {"types": ["sensor_msgs/msg/LaserScan"], "publishers": [endpoint("/sllidar_node")],
                                      "subscribers": []}
    assert car["topics"]["/cmd_vel"]["subscribers"] == [endpoint("/motor_commands")]  # the duplicate is gone
    assert [e["node"] for e in car["topics"]["/parameter_events"]["publishers"]] == ["/_NODE_NAME_UNKNOWN_",
                                                                                    "/sllidar_node"]
    assert car["services"] == [{"name": "/start_motor", "type": "std_srvs/srv/Empty", "node": "/sllidar_node"},
                               {"name": "/stop_motor", "type": "std_srvs/srv/Empty", "node": "/sllidar_node"}]


def test_car_view_keeps_the_rosbridge_when_nothing_is_ignored():
    car = im.car_view(graph(), OWN, ())
    assert "/rosapi" in car["nodes"] and "/client_count" in car["topics"]
    assert {"name": "/rosapi/topics", "type": "rosapi_msgs/srv/Topics", "node": "/rosapi"} in car["services"]


def test_document_has_the_schema_shape_and_is_stable_under_reordering():
    doc = document()
    assert list(doc) == ["schema", "robot_id", "evidence", "profile", "domain_id", "captured_at", "capture", "nodes",
                         "topics", "services"]
    assert doc["schema"] == "hive.interface.v1" and doc["evidence"] == "emulated"
    assert doc["capture"] == {"tool": "scripts/interface_manifest.py", "seconds": 6.0, "rmw": "rmw_cyclonedds_cpp",
                              "ignored_nodes": ["/rosapi", "/rosapi_params", "/rosbridge_websocket"], "notes": []}
    scan = next(topic for topic in doc["topics"] if topic["name"] == "/scan")
    assert scan == {"name": "/scan", "type": "sensor_msgs/msg/LaserScan", "publishers": [endpoint("/sllidar_node")],
                    "subscribers": [], "rate_hz": 7.2, "frame_id": "laser", "sample": STATS["/scan"]["sample"]}
    unsampled = next(topic for topic in doc["topics"] if topic["name"] == "/cmd_vel")
    assert (unsampled["rate_hz"], unsampled["frame_id"], unsampled["sample"]) == (None, None, {})

    shuffled = graph()
    shuffled["nodes"].reverse()
    shuffled["services"].reverse()
    shuffled["topics"] = dict(reversed(list(shuffled["topics"].items())))
    again = im.build_document(meta(), im.car_view(shuffled, OWN, im.DEFAULT_IGNORED_NODES), STATS)
    assert json.dumps(again) == json.dumps(doc)


def test_summaries_per_message_type():
    inf = float("inf")
    scan = SimpleNamespace(header=SimpleNamespace(frame_id="laser"), ranges=[inf, 1.0, float("nan"), 2.0],
                           angle_min=-3.14159274, angle_max=3.14159274, range_min=0.15000000596, range_max=12.0)
    assert im.summarize(im.SCAN_TYPE, scan) == ("laser", {"beams": 4, "angle_min": -3.1416, "angle_max": 3.1416,
                                                           "range_min": 0.15, "range_max": 12.0, "inf_fraction": 0.5})
    image = SimpleNamespace(header=SimpleNamespace(frame_id="camera"), width=640, height=480, encoding="rgb8",
                            step=1920, is_bigendian=0)
    assert im.summarize(im.IMAGE_TYPE, image) == ("camera", {"width": 640, "height": 480, "encoding": "rgb8",
                                                             "step": 1920, "is_bigendian": 0})
    assert im.summarize(im.STRING_TYPE, SimpleNamespace(data="153,1,153,1\n")) == (None, {"length_of_last": 12})
    assert im.summarize("rcl_interfaces/msg/Log", SimpleNamespace(msg="x")) == (None, {})


def test_topic_stat_rate_needs_two_messages():
    message = SimpleNamespace(data="OK")
    assert im.topic_stat(im.STRING_TYPE, 36, 10.0, 15.0, message)["rate_hz"] == 7.0
    assert im.topic_stat(im.STRING_TYPE, 1, 10.0, 10.0, message) == {"rate_hz": None, "frame_id": None,
                                                                    "sample": {"length_of_last": 2}}
    assert im.topic_stat(im.STRING_TYPE, 0, None, None, None) == {"rate_hz": None, "frame_id": None, "sample": {}}


# ---------------------------------------------------------------- diff: every kind of difference is reported


def changed(edit):
    doc = copy.deepcopy(document())
    edit(doc)
    return doc


def topic(doc, name):
    return next(t for t in doc["topics"] if t["name"] == name)


DIFFERENT = [
    pytest.param(lambda d: d["nodes"].append("/odom_node"), "node only in b: /odom_node", id="extra_node"),
    pytest.param(lambda d: d["topics"].append({**topic(d, "/scan"), "name": "/odom"}), "topic only in b: /odom",
                 id="extra_topic"),
    pytest.param(lambda d: d["topics"].remove(topic(d, "/ros_data")), "topic only in a: /ros_data", id="missing_topic"),
    pytest.param(lambda d: topic(d, "/cmd_vel").update(type="geometry_msgs/msg/TwistStamped"),
                 "topic /cmd_vel: type differs", id="type"),
    pytest.param(lambda d: topic(d, "/scan")["publishers"][0].update(node="/rplidar_node"),
                 "topic /scan: publishers differ", id="publisher_node"),
    pytest.param(lambda d: topic(d, "/scan")["publishers"][0].update(reliability="best_effort"),
                 "topic /scan: publishers differ", id="publisher_qos"),
    pytest.param(lambda d: topic(d, "/cmd_vel")["subscribers"].append(endpoint("/teleop")),
                 "topic /cmd_vel: subscribers differ", id="second_subscriber"),
    pytest.param(lambda d: topic(d, "/scan").update(frame_id="laser_frame"), "topic /scan: frame_id differs",
                 id="frame_id"),
    pytest.param(lambda d: topic(d, "/scan")["sample"].update(range_min=0.05), "topic /scan: sample.range_min differs",
                 id="scan_geometry"),
    pytest.param(lambda d: topic(d, "/scan")["sample"].update(beams=720), "topic /scan: sample.beams differs",
                 id="beams"),
    pytest.param(lambda d: topic(d, "/scan").update(rate_hz=5.5), "topic /scan: rate_hz differs by more than 20%",
                 id="rate_far_apart"),
    pytest.param(lambda d: topic(d, "/scan").update(rate_hz=None), "topic /scan: rate_hz differs", id="rate_missing"),
    pytest.param(lambda d: d["services"].pop(), "service only in a: /stop_motor [std_srvs/srv/Empty] of /sllidar_node",
                 id="missing_service"),
    pytest.param(lambda d: d.update(domain_id=42), "domain_id differs", id="domain"),
    pytest.param(lambda d: d.update(robot_id="gripper_01"), "robot_id differs", id="robot"),
]


@pytest.mark.parametrize("edit, expect", DIFFERENT)
def test_diff_reports_the_difference(edit, expect):
    differences, _ = im.diff_documents(document(), changed(edit))
    print("DIFFERENT:", differences)
    assert any(expect in difference for difference in differences), differences


def test_diff_same_graph_is_the_same_and_statistics_are_only_notes():
    def later(doc):
        doc.update(captured_at="2026-12-01T00:00:00Z", evidence="observed", profile="desktop")
        doc["capture"].update(rmw="rmw_fastrtps_cpp")
        topic(doc, "/scan").update(rate_hz=7.9)  # within 20 %
        topic(doc, "/scan")["sample"].update(inf_fraction=0.31)
        topic(doc, "/ros_data")["sample"].update(length_of_last=9)

    differences, notes = im.diff_documents(document(), changed(later))
    assert differences == []
    for key in ("captured_at", "capture", "evidence", "profile", "sample.inf_fraction", "sample.length_of_last"):
        assert any(key in note for note in notes), (key, notes)


def write(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def test_diff_cli_exit_status_and_verdict_line(tmp_path, capsys):
    a = write(tmp_path / "a.json", document())
    b = write(tmp_path / "b.json", changed(lambda d: topic(d, "/scan").update(frame_id="laser_frame")))
    assert im.main(["diff", a, b]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-1] == "INTERFACE DIFF: DIFFERENT (1 differences)" and out[0].startswith("DIFF  topic /scan: frame_id")
    assert im.main(["diff", a, a]) == 0
    assert capsys.readouterr().out.splitlines() == ["INTERFACE DIFF: SAME"]
    print("\n".join(out))


def test_diff_cli_refuses_what_is_not_a_document(tmp_path, capsys):
    a = write(tmp_path / "a.json", document())
    other = write(tmp_path / "other.json", {"schema": "hive.emulator-truth.v1"})
    (tmp_path / "broken.json").write_text("{nope", encoding="utf-8")
    for bad in (other, str(tmp_path / "broken.json"), str(tmp_path / "absent.json")):
        assert im.main(["diff", a, bad]) == 2
        err = capsys.readouterr().err
        print("REJECTED:", err.strip())
        assert "is not a hive.interface.v1 document" in err or "cannot read" in err


# ---------------------------------------------------------------- capture: acceptance (after the refusals)


def test_capture_writes_the_default_path_of_the_evidence_class(tmp_path, capsys):
    status, root, environ = run_capture(tmp_path, ["lidar_01", "--seconds", "2"])
    assert status == 0, capsys.readouterr().err
    written = root / "knowledge" / "emulated" / "lidar_01.json"
    doc = json.loads(written.read_text(encoding="utf-8"))
    assert (doc["robot_id"], doc["evidence"], doc["profile"], doc["domain_id"]) == ("lidar_01", "emulated", "laptop", 43)
    assert doc["capture"]["seconds"] == 2.0 and doc["nodes"] == ["/motor_commands", "/sllidar_node"]
    assert written.read_text(encoding="utf-8").endswith("}\n")
    assert environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] == "LOCALHOST" and "ROS_STATIC_PEERS" not in environ
    assert "lidar_01 (emulated, domain 43): 2 nodes, 4 topics, 2 services" in capsys.readouterr().out


def test_capture_of_a_real_robot_is_observed_and_reaches_it_by_static_peer(tmp_path):
    status, root, environ = run_capture(tmp_path, ["lidar_01"], profile="desktop")
    assert status == 0
    doc = json.loads((root / "knowledge" / "observed" / "lidar_01.json").read_text(encoding="utf-8"))
    assert (doc["evidence"], doc["profile"]) == ("observed", "desktop")
    assert environ["ROS_STATIC_PEERS"] == "192.168.1.52"
    assert not (root / "knowledge" / "emulated").exists()


def test_capture_ignore_node_replaces_the_default_list(tmp_path):
    status, root, _ = run_capture(tmp_path, ["lidar_01", "--ignore-node", "/motor_commands"])
    assert status == 0
    doc = json.loads((root / "knowledge" / "emulated" / "lidar_01.json").read_text(encoding="utf-8"))
    assert doc["capture"]["ignored_nodes"] == ["/motor_commands"]
    assert "/rosapi" in doc["nodes"] and "/motor_commands" not in doc["nodes"]


def test_stub_car_captured_in_a_test_domain():
    pytest.importorskip("rclpy", reason="rclpy is not importable: source scripts/ros_local_env.sh to run this test")
    stub = subprocess.Popen([sys.executable, str(STUB), "--domain", "61", "--hold", "60"], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env={**os.environ, "ROS_DOMAIN_ID": "61"})
    try:
        assert "stub_car: pid" in stub.stdout.readline()
        car, stats, rmw, notes = im.capture_domain(61, 3.0, 3.0, ())
    finally:
        stub.send_signal(signal.SIGTERM)
        stub.wait(timeout=10)
    doc = im.build_document(meta(robot_id="stub", domain_id=61, rmw=rmw, ignored_nodes=(), notes=notes), car, stats)
    print(json.dumps(doc, indent=1)[:1500])
    assert doc["nodes"] == ["/stub_bridge", "/stub_sensors"] and notes == []
    topics = {t["name"]: t for t in doc["topics"]}
    assert {"/scan", "/camera/raw", "/ros_data", "/cmd_vel", "/rosout", "/parameter_events"} <= set(topics)
    scan = topics["/scan"]
    assert scan["type"] == im.SCAN_TYPE and scan["publishers"] == [endpoint("/stub_sensors")]
    assert scan["subscribers"] == [] and scan["frame_id"] == "laser" and 8.5 <= scan["rate_hz"] <= 11.5
    assert scan["sample"] == {"beams": 360, "angle_min": -3.1416, "angle_max": 3.1416, "range_min": 0.15,
                              "range_max": 12.0, "inf_fraction": 0.25}
    image = topics["/camera/raw"]
    assert image["sample"] == {"width": 16, "height": 12, "encoding": "rgb8", "step": 48, "is_bigendian": 0}
    assert image["frame_id"] == "camera" and 4.0 <= image["rate_hz"] <= 6.0
    assert topics["/ros_data"]["sample"] == {"length_of_last": 8} and topics["/ros_data"]["frame_id"] is None
    assert topics["/cmd_vel"]["subscribers"] == [endpoint("/stub_bridge")] and topics["/cmd_vel"]["rate_hz"] is None
    assert {"name": "/stub_start_motor", "type": "std_srvs/srv/Empty", "node": "/stub_sensors"} in doc["services"]
    assert not any("parameters" in s["name"] or "type_description" in s["name"] for s in doc["services"])
    time.sleep(0.2)
