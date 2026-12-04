"""scripts/body_lint.py: the body's declared facts against the car code's extracted facts, and the gap report.

Every check is shown rejecting a deliberately bad case (Phase A3, falsification first). The fixtures are a tmp
tree: robots/, fleet.<profile>.yaml with `repos`, knowledge/index/<id>.json in the hive.knowledge-index.v1
contract format, knowledge/{emulated,observed}/<id>.json and a git checkout standing in for Hive. The knowledge
index API (hive_agent.knowledge.index, Phase A3 worker W1) is replaced by fakes that follow the contract: a
missing or stale index raises.
"""
import copy
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import body_lint
from hive_agent.body import schema

REPO = Path(__file__).resolve().parents[2]

ROVER, CAM = "rover_01", "cam_01"
CAR, DEP = "car-ws", "lidar-driver"
CAR_COMMIT = "87ba556ebeef13a058d1f2f0b5998de6a105ece0"
DEP_COMMIT = "34300099fadfc772965962dec837bf436706188f"
OTHER_COMMIT = "0123456789abcdef0123456789abcdef01234567"
BRIDGE = "src/bridge/bridge/motor_commands.py"
SKETCH = "src/sketch/sketch.ino"
HELPERS = "src/sketch/helpers.cpp"
START = "src/bringup/launch/start.launch.py"
NODE_CPP = "src/node.cpp"
VIEW = "launch/view_launch.py"
OTHER_LAUNCH = "launch/other_launch.py"
ROVER_REPOS = (
    {"name": CAR, "url": "https://example.invalid/car-ws", "commit": CAR_COMMIT, "role": "car"},
    {"name": DEP, "url": "https://example.invalid/lidar-driver", "commit": DEP_COMMIT, "role": "dependency",
     "note": "upstream HEAD; the commit on the car is unknown"},
)
APP_JSX = "\n".join([f"// line {n}" for n in range(1, 29)] + [
    '  { name: "/cmd_vel", type: "geometry_msgs/msg/Twist" },',
    '  { name: "/camera/raw", type: "sensor_msgs/msg/Image" },',
    "// end",
]) + "\n"


# ------------------------------------------------------------------------------------------ builders


def unknown():
    return {"value": None, "evidence": {"class": "unknown"}}


def declared(value, source, contains="x", **extra):
    return {"value": value, "evidence": {"class": "declared", "source": source, "contains": contains, **extra}}


def inferred(value, note):
    return {"value": value, "evidence": {"class": "inferred", "note": note}}


def fields(model):
    return [name for name in model.model_fields if name not in ("id", "kind", "deadband", "response")]


def item(model, ident, kind, facts, **extra):
    return {"id": ident, "kind": kind, **{name: facts.get(name, unknown()) for name in fields(model)}, **extra}


def drive(facts):
    return item(schema.DriveActuator, "drive", "differential_drive", facts,
                deadband={name: unknown() for name in schema.Deadband.model_fields},
                response={name: unknown() for name in schema.Response.model_fields})


def body_file(robot_id, sources, sensors, actuators, primitives, skills, capabilities):
    return {
        "schema": "hive.body.v1",
        "sources": sources,
        "identity": {"robot_id": robot_id, "name": f"test robot {robot_id}"},
        "morphology": "wheeled_ground",
        "body": {name: unknown() for name in schema.BodyGroup.model_fields},
        "sensors": sensors,
        "actuators": actuators,
        "primitives": primitives,
        "skills": skills,
        "localization": {"method": "none"},
        "frames": {"base": unknown()},
        "safety": {"v_max_mps": 0.3, "w_max_radps": 2.0, "note": "test policy, not a car property"},
        "places": {"parked_at": unknown()},
        "agenticros": {"kind": "rover", "capabilities": capabilities},
    }


def car(lines):
    return f"{CAR}:{BRIDGE}:{lines}"


def dep(path, lines):
    return f"{DEP}:{path}:{lines}"


def rover_body():
    lidar = item(schema.LidarSensor, "lidar", "lidar", {
        "topic": declared("/scan", dep(NODE_CPP, 62)),
        "type": declared("sensor_msgs/msg/LaserScan", dep(NODE_CPP, 62)),
        "qos_depth": declared(10, dep(NODE_CPP, 62)),
        "node": declared("lidar_node", dep(VIEW, 66)),
        "services": declared(["/start_motor", "/stop_motor"], dep(NODE_CPP, "303-306")),
        "range_min_m": inferred(0.15, "plan value; CONFLICT: src/node.cpp:228 sets range_min = 0.05; Phase D0 decides"),
    })
    drive_item = drive({
        "cmd_topic": declared("/cmd_vel", car("16-21")),
        "cmd_type": declared("geometry_msgs/msg/Twist", car("16-21")),
        "cmd_qos_depth": declared(10, car("16-21")),
        "bridge_node": declared("motor_commands", car(13)),
        "debug_topics": declared(["/ros_data", "/esp_data"], car("23-24")),
        "wheel_base_m": declared(0.2032, car(32)),
        "pwm_full_scale_mps": declared(0.5, car(48)),
        "pwm_max": declared(255, car(48)),
        "holds_last_command": inferred(True, "loop() has no time-based stop: ino.sketch.loop.time_based_stop = false "
                                             "(sketch.ino:42-57)"),
    })
    sources = {CAR: {"url": "https://example.invalid/car-ws", "commit": CAR_COMMIT},
               DEP: {"url": "https://example.invalid/lidar-driver", "commit": DEP_COMMIT}}
    return body_file(ROVER, sources, [lidar], [drive_item], ["read", "check_fresh", "timed_move", "stop", "wait"],
                     {"scan_route": {"requires": ["read", "check_fresh", "lidar.topic", "lidar.type"]}},
                     ["list_topics", "subscribe_once", "timed_move"])


def emulated_overlay(robot_id, values):
    return {"schema": "hive.body-emulated.v1", "robot_id": robot_id,
            "facts": {key: {"value": value, "evidence": {"class": "emulated", "note": "ASSUMED: test value"}}
                      for key, value in values.items()}}


def measured_overlay(robot_id, facts):
    return {"schema": "hive.body-measured.v1", "robot_id": robot_id, "facts": facts}


def cam_body(hive_commit):
    def hive(line):
        return f"hive:src/App.jsx:{line}"

    camera = item(schema.CameraSensor, "camera", "camera", {
        "topic": declared("/camera/raw", hive(30), 'name: "/camera/raw"', note="Phase D0 observes the car's topic"),
        "type": declared("sensor_msgs/msg/Image", hive(30), 'type: "sensor_msgs/msg/Image"'),
    })
    drive_item = drive({
        "cmd_topic": declared("/cmd_vel", hive(29), 'name: "/cmd_vel"'),
        "cmd_type": declared("geometry_msgs/msg/Twist", hive(29), 'type: "geometry_msgs/msg/Twist"'),
        "wheel_base_m": inferred(0.2032, "same drive bridge as the rover (test)"),
    })
    sources = {"hive": {"url": "https://example.invalid/hive", "commit": hive_commit}}
    return body_file(CAM, sources, [camera], [drive_item],
                     ["read", "check_fresh", "snapshot", "timed_move", "stop", "wait"],
                     {"capture_image": {"requires": ["snapshot", "camera.topic", "camera.type"]}},
                     ["subscribe_once", "take_snapshot", "timed_move"])


def fact(key, value, path, lines, repo=CAR, cls="declared", method="ast", note=None):
    start, end = (lines, lines) if isinstance(lines, int) else lines
    commit = {CAR: CAR_COMMIT, DEP: DEP_COMMIT}[repo]
    out = {"key": key, "value": value, "class": cls,
           "source": {"repo": repo, "commit": commit, "path": path, "line_start": start, "line_end": end,
                      "method": method}}
    return {**out, "note": note} if note is not None else out


def rover_facts():
    mc = "ros.motor_commands"
    cb = f"{mc}.callback.cmd_vel_callback"
    return [
        fact(f"{mc}.name", "motor_commands", BRIDGE, 13),
        fact(f"{mc}.sub.cmd_vel.msg_type", "geometry_msgs/msg/Twist", BRIDGE, 17),
        fact(f"{mc}.sub.cmd_vel.topic", "cmd_vel", BRIDGE, 18),
        fact(f"{mc}.sub.cmd_vel.callback", "cmd_vel_callback", BRIDGE, 19),
        fact(f"{mc}.sub.cmd_vel.qos_depth", 10, BRIDGE, 20),
        fact(f"{mc}.pub.esp_data.topic", "esp_data", BRIDGE, 23),
        fact(f"{mc}.pub.esp_data.msg_type", "std_msgs/msg/String", BRIDGE, 23),
        fact(f"{mc}.pub.ros_data.topic", "ros_data", BRIDGE, 24),
        fact(f"{mc}.pub.ros_data.msg_type", "std_msgs/msg/String", BRIDGE, 24),
        fact("serial.motor_commands.port", "/dev/ttyUSB0", BRIDGE, 27),
        fact("serial.motor_commands.baud", 9600, BRIDGE, 27),
        fact(f"{cb}.const.wheel_base", 0.2032, BRIDGE, 32),
        fact(f"{cb}.scale.left_speed_normalized.divisor", 0.5, BRIDGE, 48),
        fact(f"{cb}.scale.left_speed_normalized.multiplier", 255, BRIDGE, 48),
        fact(f"{cb}.scale.left_speed_normalized.clamp", 255, BRIDGE, 48),
        fact(f"{mc}.timers", 0, BRIDGE, (9, 65), cls="inferred", note="no create_timer / create_wall_timer"),
        fact("ino.sketch.serial.baud", 9600, HELPERS, 18, method="regex"),
        fact("ino.sketch.serial.format", "%d,%d,%d,%d", SKETCH, 49, method="regex"),
        fact("ino.sketch.loop.replies", ["OK", "ERR"], SKETCH, (52, 54), method="regex"),
        fact("ino.sketch.loop.time_based_stop", False, SKETCH, (42, 57), cls="inferred", method="regex",
             note="absence: no millis(), micros(), timer or watchdog in loop() or the functions it calls"),
        fact("launch.start.launch.py.node.teleop.package", "teleop_twist_keyboard", START, 19),
        fact("launch.start.launch.py.include.view_launch.py.package", "lidar_driver", START, 36),
        fact("launch.start.launch.py.include.view_launch.py.arg.scan_mode", "Standard", START, 42),
        # the dependency
        fact("pkg.lidar_driver.name", "lidar_driver", "package.xml", 4, repo=DEP, method="xml"),
        fact("cmake.lidar_driver.executable.lidar_node", [NODE_CPP], "CMakeLists.txt", 40, repo=DEP, method="regex"),
        fact("ros.lidar_node.name", "lidar_node", NODE_CPP, 59, repo=DEP, method="regex"),
        fact("ros.lidar_node.pub.scan.topic", "scan", NODE_CPP, 62, repo=DEP, method="regex"),
        fact("ros.lidar_node.pub.scan.msg_type", "sensor_msgs/msg/LaserScan", NODE_CPP, 62, repo=DEP, method="regex"),
        fact("ros.lidar_node.pub.scan.qos_depth", 10, NODE_CPP, 62, repo=DEP, method="regex"),
        fact("ros.lidar_node.param.frame_id.default", "laser_frame", NODE_CPP, 76, repo=DEP, method="regex"),
        fact("ros.lidar_node.msg.scan_msg.range_min", 0.05, NODE_CPP, 228, repo=DEP, method="regex"),
        fact("ros.lidar_node.srv.stop_motor.srv_type", "std_srvs/srv/Empty", NODE_CPP, 303, repo=DEP, method="regex"),
        fact("ros.lidar_node.srv.start_motor.srv_type", "std_srvs/srv/Empty", NODE_CPP, 305, repo=DEP, method="regex"),
        fact("launch.view_launch.py.config.frame_id.default", "laser", VIEW, 17, repo=DEP),
        fact("launch.view_launch.py.node.lidar_node.package", "lidar_driver", VIEW, 64, repo=DEP),
        fact("launch.view_launch.py.node.lidar_node.executable", "lidar_node", VIEW, 65, repo=DEP),
        fact("launch.view_launch.py.node.lidar_node.name", "lidar_node", VIEW, 66, repo=DEP),
        fact("launch.view_launch.py.node.rviz2.package", "rviz2", VIEW, 77, repo=DEP),
        fact("launch.other_launch.py.node.lidar_node.name", "lidar_node", OTHER_LAUNCH, 10, repo=DEP),
    ]


def index_doc(robot_id, repos, facts, gaps=()):
    chunks = [{"repo": f["source"]["repo"], "path": f["source"]["path"], "line_start": f["source"]["line_start"],
               "line_end": f["source"]["line_end"], "kind": "window", "symbol": None, "text": "..."}
              for f in facts if "source" in f]
    return {"schema": "hive.knowledge-index.v1", "robot_id": robot_id, "built_at": "2026-11-18T12:00:00Z",
            "repos": [{k: r[k] for k in ("name", "url", "commit", "role")} for r in repos],
            "facts": copy.deepcopy(facts), "chunks": chunks, "gaps": list(gaps)}


def manifest(robot_id, evidence, topics, services=()):
    return {
        "schema": "hive.interface.v1", "robot_id": robot_id, "evidence": evidence,
        "profile": "laptop" if evidence == "emulated" else "desktop", "domain_id": 90,
        "captured_at": "2026-11-18T12:00:00Z",
        "capture": {"tool": "scripts/interface_manifest.py", "seconds": 6.0, "rmw": "rmw_cyclonedds_cpp",
                    "ignored_nodes": [], "notes": []},
        "nodes": [],
        "topics": [{"name": name, "type": kind, "publishers": [], "subscribers": [], "rate_hz": None,
                    "frame_id": None, "sample": {}} for name, kind in topics],
        "services": [{"name": name, "type": kind, "node": "/x"} for name, kind in services],
    }


# ------------------------------------------------------------------------------------------ the tree


def write_yaml(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def git_checkout(path, files):
    path.mkdir(parents=True)
    for rel, text in files.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True)
        (path / rel).write_text(text, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.invalid", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "fixture"]):
        subprocess.run(["git", "-C", str(path), *args], check=True, env=env, capture_output=True)
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], check=True, env=env, capture_output=True,
                          text=True).stdout.strip()


class Tree:
    """A tmp repo root with two robots: ROVER (car repo + dependency) and CAM (no repo, cites Hive)."""

    def __init__(self, root):
        self.root = root
        self.hive = root / "hive_checkout"
        self.hive_commit = git_checkout(self.hive, {"src/App.jsx": APP_JSX})
        self.repos = {ROVER: [dict(r) for r in ROVER_REPOS], CAM: []}
        self.write_fleet()
        self.write_body(ROVER, rover_body())
        write_yaml(self.robots / f"{ROVER}.emulated.yaml",
                   emulated_overlay(ROVER, {"drive.pwm_start": 60, "lidar.rate_hz": 7.2}))
        self.write_body(CAM, cam_body(self.hive_commit))
        self.write_index(ROVER, rover_facts())
        self.write_index(CAM, [], gaps=["no repo listed for this robot in fleet.laptop.yaml: empty index"])
        write_json(root / "knowledge" / "emulated" / f"{CAM}.json",
                   manifest(CAM, "emulated", [("/camera/raw", "sensor_msgs/msg/Image"),
                                              ("/cmd_vel", "geometry_msgs/msg/Twist")]))

    @property
    def robots(self):
        return self.root / "robots"

    def write_fleet(self):
        for profile in ("laptop", "desktop"):
            write_yaml(self.root / f"fleet.{profile}.yaml", {
                "schema": "hive.fleet.v1", "profile": profile,
                "robots": [{"id": rid, "repos": repos} for rid, repos in self.repos.items()]})

    def write_body(self, robot_id, data):
        write_yaml(self.robots / f"{robot_id}.yaml", data)

    def write_index(self, robot_id, facts, gaps=(), repos=None):
        repos = self.repos[robot_id] if repos is None else repos
        write_json(self.root / "knowledge" / "index" / f"{robot_id}.json", index_doc(robot_id, repos, facts, gaps))

    def edit_body(self, robot_id, edit):
        path = self.robots / f"{robot_id}.yaml"
        self.write_body(robot_id, edit(yaml.safe_load(path.read_text(encoding="utf-8"))))

    def edit_rover_fact(self, key, new_fact):
        def edit(data):
            group, field = key.split(".", 1)
            for part in ("sensors", "actuators"):
                for entry in data[part]:
                    if entry["id"] == group:
                        entry[field] = new_fact
            return data
        self.edit_body(ROVER, edit)


class FakeKnowledgeError(Exception):
    pass


def fake_fleet_repos(root, profile, robot_id):
    data = yaml.safe_load((Path(root) / f"fleet.{profile}.yaml").read_text(encoding="utf-8"))
    robot = next(r for r in data["robots"] if r["id"] == robot_id)
    return [dict(r) for r in robot["repos"]]


def fake_load_index(root, robot_id, profile):
    """The contract of hive_agent.knowledge.index.load_index: refuses a missing or stale index."""
    path = Path(root) / "knowledge" / "index" / f"{robot_id}.json"
    if not path.is_file():
        raise FakeKnowledgeError(f"no knowledge index for {robot_id}: {path} does not exist")
    doc = json.loads(path.read_text(encoding="utf-8"))
    pins = {r["name"]: r["commit"] for r in fake_fleet_repos(root, profile, robot_id)}
    got = {r["name"]: r["commit"] for r in doc["repos"]}
    if pins != got:
        raise FakeKnowledgeError(f"stale knowledge index for {robot_id}: indexed {got}, fleet.{profile}.yaml {pins}")
    return doc


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(body_lint, "load_index", fake_load_index)
    monkeypatch.setattr(body_lint, "fleet_repos", fake_fleet_repos)
    return Tree(tmp_path)


def run(tree, profile="laptop", *args, environ=None, capsys=None):
    env = {"HIVE_FLEET": profile, "HIVE": str(tree.hive)} if environ is None else environ
    code = body_lint.main(["--root", str(tree.root), *args], environ=env)
    out = capsys.readouterr().out.splitlines() if capsys is not None else []
    return code, out


def fails(out):
    return [line for line in out if line.startswith("FAIL")]


def gaps(out):
    return [line for line in out if line.startswith("GAP")]


def assert_one_fail(code, out, *needles):
    """Exit 1, a FAIL verdict, and exactly one FAIL line containing every needle."""
    assert code == 1, "\n".join(out)
    assert re.fullmatch(r"BODY LINT: FAIL \(\d+ problems\)", out[-1]), out[-1]
    hits = [line for line in fails(out) if all(n in line for n in needles)]
    assert len(hits) == 1, "\n".join(out)
    return hits[0]


# ------------------------------------------------------------------------------------ the clean case


def test_clean_fixture_is_ok_on_the_laptop(tree, capsys):
    code, out = run(tree, capsys=capsys)
    assert fails(out) == [], "\n".join(out)
    assert code == 0
    assert re.fullmatch(r"BODY LINT: OK \(2 robots, \d+ gaps\)", out[-1]), out[-1]
    assert int(re.search(r"(\d+) gaps", out[-1]).group(1)) == len(gaps(out))


def test_clean_rover_alone_is_ok_on_the_desktop(tree, capsys):
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    assert fails(out) == [], "\n".join(out)
    assert code == 0 and out[-1].startswith("BODY LINT: OK (1 robots, ")


# --------------------------------------------------------------- declared facts against the car's code


def test_wheel_base_that_differs_from_the_code_fails_citing_the_line(tree, capsys):
    tree.edit_rover_fact("drive.wheel_base_m", declared(0.25, car(32)))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.wheel_base_m")
    assert f"{CAR}:{BRIDGE}:32" in line
    assert f"body says 0.25, {BRIDGE}:32 declares 0.2032" in line
    assert "ros.motor_commands.callback.cmd_vel_callback.const.wheel_base" in line


def test_int_claim_that_differs_fails(tree, capsys):
    tree.edit_rover_fact("drive.pwm_max", declared(200, car(48)))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.pwm_max")
    assert "body says 200" in line and f"{BRIDGE}:48 declares 255" in line


def test_declared_claim_resting_on_an_inferred_code_fact_fails(tree, capsys):
    tree.edit_rover_fact("drive.holds_last_command", declared(True, f"{CAR}:{SKETCH}:42-57"))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.holds_last_command")
    assert "declared claim rests on an inferred/unresolved code fact" in line
    assert "ino.sketch.loop.time_based_stop" in line and f"{SKETCH}:42-57" in line


def test_declared_claim_resting_on_an_unresolved_code_fact_fails(tree, capsys):
    facts = [fact(f["key"], None, NODE_CPP, 62, repo=DEP, cls="unresolved", method="regex",
                  note="QoS depth is a variable") if f["key"] == "ros.lidar_node.pub.scan.qos_depth" else f
             for f in rover_facts()]
    tree.write_index(ROVER, facts)
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "lidar.qos_depth")
    assert "declared claim rests on an inferred/unresolved code fact" in line
    assert "ros.lidar_node.pub.scan.qos_depth" in line and "unresolved" in line


def test_declared_claim_with_no_extracted_fact_in_range_fails(tree, capsys):
    tree.edit_rover_fact("drive.wheel_base_m", declared(0.2032, car("100-101")))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.wheel_base_m")
    assert "no extracted fact" in line and f"{BRIDGE}:100-101" in line


def test_declared_claim_citing_a_file_without_facts_fails(tree, capsys):
    tree.edit_rover_fact("drive.wheel_base_m", declared(0.2032, f"{CAR}:src/other.py:32"))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.wheel_base_m")
    assert "no extracted fact" in line and "src/other.py" in line


def test_declared_claim_with_only_other_typed_facts_in_range_fails(tree, capsys):
    # line 18 holds only the topic string; a number claimed there has no fact of its type
    tree.edit_rover_fact("drive.cmd_qos_depth", declared(10, car(18)))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.cmd_qos_depth")
    assert "no extracted fact" in line


def test_list_claim_with_an_element_the_code_lacks_fails(tree, capsys):
    tree.edit_rover_fact("drive.debug_topics", declared(["/ros_data", "/esp_debug"], car("23-24")))
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.debug_topics", "body says")
    assert '"/esp_debug"' in line
    # the element is also absent from every extracted fact and manifest: the topic check says so too
    assert any("drive.debug_topics" in x and '"/esp_debug"' in x and "neither" in x for x in fails(out)), out


def test_topic_names_match_relative_to_absolute_and_services_by_key(tree, capsys):
    # /cmd_vel <- 'cmd_vel'; /scan <- 'scan'; /start_motor, /stop_motor <- the srv keys (no name fact)
    code, out = run(tree, capsys=capsys)
    assert fails(out) == [] and code == 0
    tree.edit_rover_fact("lidar.services", declared(["/start_motor", "/halt_motor"], dep(NODE_CPP, "303-306")))
    code, out = run(tree, capsys=capsys)
    assert_one_fail(code, out, ROVER, "lidar.services", '"/halt_motor"', "body says")


def test_a_topic_claim_does_not_match_a_service_key(tree, capsys):
    tree.edit_rover_fact("lidar.topic", declared("/stop_motor", dep(NODE_CPP, "303")))
    code, out = run(tree, capsys=capsys)
    assert_one_fail(code, out, ROVER, "lidar.topic", "body says \"/stop_motor\"")


def test_body_commit_that_differs_from_the_fleet_pin_fails(tree, capsys):
    tree.edit_body(ROVER, lambda d: {**d, "sources": {**d["sources"], CAR: {**d["sources"][CAR],
                                                                            "commit": OTHER_COMMIT}}})
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, CAR, OTHER_COMMIT)
    assert CAR_COMMIT in line and "fleet.laptop.yaml" in line


def test_body_commit_of_a_dependency_that_differs_from_the_fleet_pin_fails(tree, capsys):
    tree.edit_body(ROVER, lambda d: {**d, "sources": {**d["sources"], DEP: {**d["sources"][DEP],
                                                                            "commit": OTHER_COMMIT}}})
    code, out = run(tree, capsys=capsys)
    assert_one_fail(code, out, ROVER, DEP, OTHER_COMMIT, DEP_COMMIT)


# -------------------------------------------------------------------------------- the knowledge index


def test_missing_index_is_refused(tree, capsys):
    (tree.root / "knowledge" / "index" / f"{ROVER}.json").unlink()
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "knowledge index refused")
    assert "does not exist" in line


def test_stale_index_is_refused(tree, capsys):
    tree.repos = {**tree.repos, ROVER: [{**r, "commit": OTHER_COMMIT} if r["name"] == DEP else r
                                        for r in tree.repos[ROVER]]}
    tree.write_fleet()  # the fleet moves the dependency's pin; the index (and the body) still have the old one
    code, out = run(tree, capsys=capsys)
    assert code == 1
    refused = [line for line in fails(out) if "knowledge index refused" in line]
    assert len(refused) == 1 and ROVER in refused[0] and "stale" in refused[0]


def test_stale_index_is_refused_even_when_the_loader_serves_it(tree, capsys, monkeypatch):
    def careless_load_index(root, robot_id, profile):
        return json.loads((Path(root) / "knowledge" / "index" / f"{robot_id}.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(body_lint, "load_index", careless_load_index)
    tree.write_index(ROVER, rover_facts(), repos=[{**r, "commit": OTHER_COMMIT} if r["name"] == CAR else r
                                                  for r in tree.repos[ROVER]])
    code, out = run(tree, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "stale", CAR)
    assert OTHER_COMMIT in line and CAR_COMMIT in line


def test_index_of_another_robot_is_refused(tree, capsys, monkeypatch):
    def wrong_robot(root, robot_id, profile):
        return {**fake_load_index(root, robot_id, profile), "robot_id": "someone_else"}

    monkeypatch.setattr(body_lint, "load_index", wrong_robot)
    code, out = run(tree, "laptop", ROVER, capsys=capsys)
    assert_one_fail(code, out, ROVER, "someone_else")


def test_malformed_index_fact_is_refused(tree, capsys):
    facts = rover_facts()
    tree.write_index(ROVER, facts[:3] + [{"key": "broken", "value": 1}] + facts[3:])
    code, out = run(tree, capsys=capsys)
    assert_one_fail(code, out, ROVER, "malformed")


def test_index_fact_method_yaml_is_accepted_and_an_unknown_method_refused(tree, capsys):
    def with_method(method):
        return [{**f, "source": {**f["source"], "method": method}} if f["key"] == "serial.motor_commands.port" else f
                for f in rover_facts()]
    tree.write_index(ROVER, with_method("toml"))
    code, out = run(tree, capsys=capsys)
    assert_one_fail(code, out, ROVER, "malformed", "method")
    tree.write_index(ROVER, with_method("yaml"))
    code, out = run(tree, capsys=capsys)
    assert code == 0 and not [line for line in out if "malformed" in line], out


def test_index_value_null_on_a_declared_fact_is_refused(tree, capsys):
    facts = [{**f, "value": None} if f["key"] == "serial.motor_commands.port" else f for f in rover_facts()]
    tree.write_index(ROVER, facts)
    code, out = run(tree, capsys=capsys)
    assert_one_fail(code, out, ROVER, "malformed", "serial.motor_commands.port")


def test_without_the_fake_the_real_loader_refuses_a_tree_without_an_index(tmp_path, capsys):
    # no monkeypatch: the lazily imported hive_agent.knowledge.index (or its absence) must refuse, never pass
    root = tmp_path / "root"
    write_yaml(root / "fleet.laptop.yaml", {"schema": "hive.fleet.v1", "profile": "laptop",
                                            "robots": [{"id": ROVER, "repos": []}]})
    write_yaml(root / "robots" / f"{ROVER}.yaml", rover_body())
    code = body_lint.main(["--root", str(root), ROVER], environ={"HIVE_FLEET": "laptop"})
    out = capsys.readouterr().out.splitlines()
    assert code == 1 and out[-1].startswith("BODY LINT: FAIL")
    assert any(ROVER in line and "knowledge index refused" in line for line in fails(out)), out


# ---------------------------------------------------------------------- sources that are not car code


def test_hive_citation_that_holds_is_a_gap_not_a_fail(tree, capsys):
    code, out = run(tree, "laptop", CAM, capsys=capsys)
    assert fails(out) == [] and code == 0, "\n".join(out)
    hits = [g for g in gaps(out) if CAM in g and "camera.topic" in g and "declared from hive" in g]
    assert len(hits) == 1 and "not the car's code" in hits[0]


def test_hive_citation_that_is_broken_fails(tree, capsys):
    def broken(data):
        data["sensors"][0]["topic"]["evidence"]["contains"] = "name: \"/camera/compressed\""
        return data

    tree.edit_body(CAM, broken)
    code, out = run(tree, "laptop", CAM, capsys=capsys)
    line = assert_one_fail(code, out, CAM, "camera.topic")
    assert "does not occur in the cited lines" in line


def test_hive_checkout_missing_fails(tree, capsys):
    code, out = run(tree, "laptop", CAM, environ={"HIVE_FLEET": "laptop", "HIVE": str(tree.root / "nowhere")},
                    capsys=capsys)
    assert_one_fail(code, out, CAM, "hive", "checkout not found")


# --------------------------------------------------------------------------- observed / measured / emulated


OBSERVED_TOPIC = {"lidar.topic": {"value": "/scan", "evidence": {"class": "observed",
                                                                 "source": "ros2 topic list on the car, 2026-12-01"}}}


def test_observed_fact_without_an_observed_manifest_fails(tree, capsys):
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, OBSERVED_TOPIC))
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "lidar.topic", "observed")
    assert f"knowledge/observed/{ROVER}.json" in line and "does not exist" in line


def test_observed_fact_missing_from_the_observed_manifest_fails(tree, capsys):
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, OBSERVED_TOPIC))
    write_json(tree.root / "knowledge" / "observed" / f"{ROVER}.json",
               manifest(ROVER, "observed", [("/cmd_vel", "geometry_msgs/msg/Twist")]))
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "lidar.topic", "observed")
    assert "does not list" in line
    write_json(tree.root / "knowledge" / "observed" / f"{ROVER}.json",
               manifest(ROVER, "observed", [("/scan", "sensor_msgs/msg/LaserScan")]))
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    assert fails(out) == [] and code == 0, "\n".join(out)


def test_observed_manifest_that_is_an_emulated_capture_fails(tree, capsys):
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, OBSERVED_TOPIC))
    write_json(tree.root / "knowledge" / "observed" / f"{ROVER}.json",
               manifest(ROVER, "emulated", [("/scan", "sensor_msgs/msg/LaserScan")]))
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    assert_one_fail(code, out, ROVER, "lidar.topic", "emulated")


def test_observed_type_must_be_the_type_of_the_groups_topic(tree, capsys):
    overlay = {"lidar.type": {"value": "sensor_msgs/msg/PointCloud2",
                              "evidence": {"class": "observed", "source": "ros2 topic info /scan on the car"}}}
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, overlay))
    write_json(tree.root / "knowledge" / "observed" / f"{ROVER}.json",
               manifest(ROVER, "observed", [("/scan", "sensor_msgs/msg/LaserScan")]))
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    assert_one_fail(code, out, ROVER, "lidar.type", "PointCloud2")


def test_observed_fact_is_not_checked_on_the_laptop(tree, capsys):
    """B1: the measured overlay is the real car's and applies on the desktop only; the laptop's view has no observed
    fact, so no manifest of the real car is needed there."""
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, OBSERVED_TOPIC))
    code, out = run(tree, "laptop", ROVER, capsys=capsys)
    assert fails(out) == [] and code == 0, "\n".join(out)


def test_emulated_value_needed_on_the_desktop_fails(tree, capsys):
    # wheel_base unknown in the body, filled by the emulated overlay: fine on the laptop, refused on the desktop
    tree.edit_rover_fact("drive.wheel_base_m", unknown())
    write_yaml(tree.robots / f"{ROVER}.emulated.yaml",
               emulated_overlay(ROVER, {"drive.pwm_start": 60, "drive.wheel_base_m": 0.2}))
    code, out = run(tree, "laptop", ROVER, capsys=capsys)
    assert fails(out) == [] and code == 0, "\n".join(out)
    code, out = run(tree, "desktop", ROVER, capsys=capsys)
    line = assert_one_fail(code, out, ROVER, "drive.wheel_base_m")
    assert "emulated" in line and "desktop" in line


def loaded_fact(model, value, cls, **evidence):
    return model.model_validate({"value": value, "evidence": {"class": cls, **evidence}})


def test_any_emulated_value_on_the_desktop_is_a_problem(tree):
    facts = {"drive.pwm_start": loaded_fact(schema.IntFact, 60, "emulated", note="ASSUMED: x")}
    problems = body_lint.evidence_problems(tree.root, ROVER, "desktop", facts)
    assert len(problems) == 1 and "drive.pwm_start" in problems[0] and "desktop" in problems[0]
    assert body_lint.evidence_problems(tree.root, ROVER, "laptop", facts) == []  # the overlay holds 60


def test_emulated_value_the_overlay_does_not_hold_is_a_problem(tree):
    facts = {"drive.pwm_start": loaded_fact(schema.IntFact, 61, "emulated", note="ASSUMED: x")}
    problems = body_lint.evidence_problems(tree.root, ROVER, "laptop", facts)
    assert len(problems) == 1 and f"robots/{ROVER}.emulated.yaml" in problems[0]


def test_measured_value_the_overlay_does_not_hold_is_a_problem(tree):
    facts = {"drive.left_gain": loaded_fact(schema.FloatFact, 0.97, "measured", source="runs/x.json")}
    problems = body_lint.evidence_problems(tree.root, ROVER, "laptop", facts)
    assert len(problems) == 1 and f"robots/{ROVER}.measured.yaml" in problems[0]
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, {
        "drive.left_gain": {"value": 0.97, "evidence": {"class": "measured", "source": "runs/x.json"}}}))
    assert body_lint.evidence_problems(tree.root, ROVER, "laptop", facts) == []


CALIB = {"method": "test sweep", "data": "runs/calib/floor/run.jsonl", "date": "2026-12-03T12:00:00Z", "by": ROVER}


def test_b0_self_measured_value_needs_its_overlay_and_its_raw_data(tree):
    facts = {"deadband.wheel_start_mps": loaded_fact(schema.FloatFact, 0.12, "self_measured", **CALIB)}
    problems = body_lint.evidence_problems(tree.root, ROVER, "laptop", facts)
    assert len(problems) == 2, problems
    assert any(f"robots/{ROVER}.self.yaml does not hold it" in p for p in problems)
    assert any("raw data runs/calib/floor/run.jsonl does not exist" in p for p in problems)
    write_yaml(tree.robots / f"{ROVER}.self.yaml", {
        "schema": "hive.body-self.v1", "robot_id": ROVER, "profile": "laptop",
        "facts": {"deadband.wheel_start_mps": {"value": 0.12, "evidence": {"class": "self_measured", **CALIB}}}})
    problems = body_lint.evidence_problems(tree.root, ROVER, "laptop", facts)
    assert len(problems) == 1 and "does not exist" in problems[0]
    (tree.root / "runs" / "calib" / "floor").mkdir(parents=True)
    (tree.root / "runs" / "calib" / "floor" / "run.jsonl").write_text("{}\n", encoding="utf-8")
    assert body_lint.evidence_problems(tree.root, ROVER, "laptop", facts) == []


def test_b0_policy_value_needs_its_key_in_the_policy_file(tree):
    key = "speed_caps.wheeled_ground.v_max_mps"
    facts = {"drive.top_speed_mps": loaded_fact(schema.FloatFact, 0.3, "policy", key=key)}
    problems = body_lint.evidence_problems(tree.root, ROVER, "laptop", facts)
    assert len(problems) == 1 and "arena/policy.yaml" in problems[0], problems
    (tree.root / "arena").mkdir(exist_ok=True)
    write_yaml(tree.root / "arena" / "policy.yaml", {"schema": "hive.policy.v1", "policy": {
        "speed_caps": {"wheeled_ground": {"v_max_mps": {"value": 0.25, "why": "test"}}}}})
    problems = body_lint.evidence_problems(tree.root, ROVER, "laptop", facts)
    assert len(problems) == 1 and f"arena/policy.yaml {key} is 0.25" in problems[0], problems
    write_yaml(tree.root / "arena" / "policy.yaml", {"schema": "hive.policy.v1", "policy": {
        "speed_caps": {"wheeled_ground": {"v_max_mps": {"value": 0.3, "why": "test"}}}}})
    assert body_lint.evidence_problems(tree.root, ROVER, "laptop", facts) == []


def test_body_that_does_not_load_fails(tree, capsys):
    tree.edit_body(ROVER, lambda d: {**d, "morphology": "submarine"})
    code, out = run(tree, "laptop", ROVER, capsys=capsys)
    assert_one_fail(code, out, ROVER, "body does not load")


# ------------------------------------------------------------------------------------- body topics


def test_topic_missing_from_the_facts_and_the_emulated_manifest_fails(tree, capsys):
    write_json(tree.root / "knowledge" / "emulated" / f"{CAM}.json",
               manifest(CAM, "emulated", [("/cmd_vel", "geometry_msgs/msg/Twist")]))
    code, out = run(tree, "laptop", CAM, capsys=capsys)
    line = assert_one_fail(code, out, CAM, "camera.topic", "/camera/raw")
    assert f"knowledge/emulated/{CAM}.json" in line


def test_topics_on_the_desktop_need_the_observed_manifest(tree, capsys):
    code, out = run(tree, "desktop", CAM, capsys=capsys)
    assert code == 1
    missing = [line for line in fails(out) if f"knowledge/observed/{CAM}.json" in line]
    assert {k for k in ("camera.topic", "drive.cmd_topic") if any(k in line for line in missing)} == {
        "camera.topic", "drive.cmd_topic"}
    write_json(tree.root / "knowledge" / "observed" / f"{CAM}.json",
               manifest(CAM, "observed", [("/camera/raw", "sensor_msgs/msg/Image"),
                                          ("/cmd_vel", "geometry_msgs/msg/Twist")]))
    code, out = run(tree, "desktop", CAM, capsys=capsys)
    assert fails(out) == [] and code == 0, "\n".join(out)


def test_rover_service_missing_from_facts_and_manifest_fails(tree, capsys):
    # the declared check passes on an inferred-free range, but no extracted fact names the service anywhere
    facts = [f for f in rover_facts() if not f["key"].startswith("ros.lidar_node.srv.stop_motor")]
    facts = facts + [fact("ros.lidar_node.halt.stop_motor", "stop_motor", NODE_CPP, 303, repo=DEP, method="regex")]
    tree.write_index(ROVER, facts)
    code, out = run(tree, "laptop", ROVER, capsys=capsys)
    assert code == 1
    assert any("lidar.services" in line and "/stop_motor" in line and "neither" in line for line in fails(out)), out


# ---------------------------------------------------------------------------------------- the gap report


def rover_gaps(tree, capsys, profile="laptop"):
    code, out = run(tree, profile, ROVER, capsys=capsys)
    assert fails(out) == [] and code == 0, "\n".join(out)
    return [g.split(f"{ROVER}: ", 1)[1] for g in gaps(out)]


def test_gap_report_lists_code_facts_the_body_ignores(tree, capsys):
    found = rover_gaps(tree, capsys)
    ignored = [g for g in found if g.startswith("code fact the body ignores: ")]
    assert f'code fact the body ignores: serial.motor_commands.port = "/dev/ttyUSB0" ({BRIDGE}:27)' in ignored
    assert f"code fact the body ignores: ino.sketch.serial.baud = 9600 ({HELPERS}:18)" in ignored
    assert f"code fact the body ignores: ros.motor_commands.timers = 0 ({BRIDGE}:9-65, inferred)" in ignored
    text = "\n".join(ignored)
    for used in ("const.wheel_base", "loop.time_based_stop", "scan_msg.range_min", "pub.scan.topic",
                 "ros.motor_commands.name"):
        assert used not in text, used  # cited by a declared fact, or named in a body note
    # the dependency: files the car's launch reaches are listed, the rest is a count
    assert f'code fact the body ignores: launch.view_launch.py.config.frame_id.default = "laser" ({VIEW}:17)' in ignored
    assert f'code fact the body ignores: ros.lidar_node.param.frame_id.default = "laser_frame" ({NODE_CPP}:76)' in ignored
    assert "other_launch" not in text and "pkg.lidar_driver.name" not in text
    assert f"code fact the body ignores: 3 more facts in 3 files of {DEP} (dependency) not reached from the car's " \
           "launch files" in ignored


def test_launched_executable_without_a_cmake_mapping_is_reached_by_its_node_name(tree, capsys):
    # add_executable(... ${VAR}) may be unresolved: the launched node's file is then the one naming that node
    facts = [fact(f["key"], None, "CMakeLists.txt", 40, repo=DEP, cls="unresolved", method="regex",
                  note="sources include a CMake variable") if f["key"].startswith("cmake.") else f
             for f in rover_facts()]
    tree.write_index(ROVER, facts)
    found = rover_gaps(tree, capsys)
    assert f'code fact the body ignores: ros.lidar_node.param.frame_id.default = "laser_frame" ({NODE_CPP}:76)' in found
    assert f"code fact the body ignores: 2 more facts in 2 files of {DEP} (dependency) not reached from the car's " \
           "launch files" in found


def test_disabled_include_is_not_followed(tree, capsys):
    facts = rover_facts() + [fact("launch.start.launch.py.include.view_launch.py.disabled", True, START, 50,
                                  method="regex")]
    tree.write_index(ROVER, facts)
    found = rover_gaps(tree, capsys)
    assert not any("launch.view_launch.py.config.frame_id.default" in g for g in found)
    # 16 dependency facts, 7 held by the body (scan pub x3, services x2, range_min note, launch node name)
    assert any(g.startswith(f"code fact the body ignores: 9 more facts in 5 files of {DEP}") for g in found), found


def test_gap_report_lists_unknowns_with_the_phase_that_measures_them_and_what_waits_on_d0(tree, capsys):
    found = rover_gaps(tree, capsys)
    # B1: self-calibration (B3) measures the physical response; every other unknown is B5's
    assert "unknown, measured in B5: drive.pwm_start (the laptop runs on the emulated value 60)" in found
    assert "unknown, measured in B5: body.length_m" in found
    assert not any(g.startswith("waits on D0: drive.pwm_start") or g.startswith("waits on D0: body.length_m")
                   for g in found)
    assert f'waits on D0: lidar.topic = "/scan" rests on {DEP} @{DEP_COMMIT[:12]}, a dependency whose commit on ' \
           "the car is unknown" in found
    assert any(g.startswith("waits on D0: lidar.range_min_m = 0.15 inferred") and "CONFLICT" in g for g in found)
    assert not any("drive.wheel_base_m" in g for g in found if g.startswith("waits on D0"))


def test_measuring_phase_is_b3_for_what_calibrate_measures_else_b5():
    # B3 filed: B3_KEYS = what scripts/calibrate.py measures (hive_agent.calib.overlay.REQUIRED_KEYS)
    assert all(body_lint.measuring_phase(k) == "B3" for k in ("deadband.wheel_start_mps", "response.v_sign",
                                                               "camera.mount_x_m", "camera.pitch_down_deg",
                                                               "drive.motor_time_constant_s"))
    assert all(body_lint.measuring_phase(k) == "B5" for k in ("gripper.starts_open", "lidar.noise_sigma_m",
                                                               "body.color_rgb", "places.parked_at", "depth.qos_depth",
                                                               "drive.left_gain", "drive.pwm_start", "body.width_m"))


def test_a_conflict_settled_by_an_observed_value_is_not_reported(tree, capsys):
    """B1: once the desktop view holds an observed value for the fact, its body note's CONFLICT is settled."""
    settled = {"lidar.range_min_m": {"value": 0.05, "evidence": {"class": "observed", "source": "/scan on the car"}}}
    write_yaml(tree.robots / f"{ROVER}.measured.yaml", measured_overlay(ROVER, settled))
    assert not any(g.startswith("waits on D0: lidar.range_min_m") for g in rover_gaps(tree, capsys))


def test_gap_report_has_no_unknown_blocks_when_requirements_are_known(tree, capsys):
    assert not any(g.startswith("unknown blocks") for g in rover_gaps(tree, capsys))


def test_gap_report_lists_unknowns_that_block_skills_and_primitives(tree, capsys):
    tree.edit_rover_fact("drive.wheel_base_m", unknown())
    tree.edit_body(ROVER, lambda d: {**d, "primitives": ["read", "check_fresh", "stop", "wait"],
                                     "skills": {"scan_route": {"requires": ["read", "lidar.topic", "lidar.frame_id"]}}})
    found = rover_gaps(tree, capsys)
    assert "unknown blocks skill scan_route: lidar.frame_id" in found


def test_gap_report_lists_claims_without_car_code_evidence(tree, capsys):
    code, out = run(tree, "laptop", CAM, capsys=capsys)
    found = [g.split(f"{CAM}: ", 1)[1] for g in gaps(out)]
    assert 'claim without car-code evidence: drive.cmd_topic = "/cmd_vel" declared from hive ' \
           "(hive:src/App.jsx:29), not the car's code" in found
    assert any(g.startswith("claim without car-code evidence: drive.wheel_base_m = 0.2032 inferred") for g in found)
    assert "index: no repo listed for this robot in fleet.laptop.yaml: empty index" in found
    assert any(g.startswith('waits on D0: camera.topic = "/camera/raw"') and "Phase D0" in g for g in found)
    rover = rover_gaps(tree, capsys)
    assert not any(g.startswith("claim without car-code evidence") for g in rover), rover


def test_gaps_only_prints_the_gap_report_and_the_verdict(tree, capsys):
    code, out = run(tree, "laptop", "--gaps-only", capsys=capsys)
    assert code == 0 and out[-1].startswith("BODY LINT: OK (2 robots, ")
    assert all(line.startswith("GAP") for line in out[:-1]) and len(out) > 5
    tree.edit_rover_fact("drive.wheel_base_m", declared(0.25, car(32)))
    code, out = run(tree, "laptop", "--gaps-only", capsys=capsys)
    assert code == 1 and out[-1] == "BODY LINT: FAIL (1 problems)" and fails(out) == []


# ------------------------------------------------------------------------------------------------ CLI


def test_profile_from_dotenv_and_none_is_refused(tree, capsys):
    (tree.root / ".env").write_text("HIVE_FLEET=desktop\n", encoding="utf-8")
    code, out = run(tree, None, ROVER, environ={"HIVE": str(tree.hive)}, capsys=capsys)
    assert code == 0 and out[-1].startswith("BODY LINT: OK (1 robots")
    (tree.root / ".env").unlink()
    code = body_lint.main(["--root", str(tree.root)], environ={})
    captured = capsys.readouterr()
    assert code == 1 and "HIVE_FLEET" in captured.err


def test_explicit_profile_wins_over_the_environment(tree, capsys):
    code, out = run(tree, "desktop", "--profile", "laptop", CAM, capsys=capsys)
    assert code == 0, "\n".join(out)  # on the desktop CAM would fail: no knowledge/observed manifest


def test_unknown_robot_id_is_a_usage_error(tree, capsys):
    code, _ = run(tree, "laptop", "nobody_01", capsys=capsys)
    assert code == 2


def test_bad_option_is_a_usage_error(tree):
    with pytest.raises(SystemExit) as exc:
        body_lint.main(["--profile", "server"], environ={})
    assert exc.value.code == 2


def test_missing_fleet_file_is_refused(tree, capsys):
    (tree.root / "fleet.laptop.yaml").unlink()
    code = body_lint.main(["--root", str(tree.root)], environ={"HIVE_FLEET": "laptop"})
    captured = capsys.readouterr()
    assert code == 1 and "fleet.laptop.yaml" in captured.err and "BODY LINT: OK" not in captured.out


# ------------------------------------------------------------------------------------- matching rules


def test_ros_name_normalisation():
    assert body_lint.ros_name("cmd_vel") == "/cmd_vel"
    assert body_lint.ros_name("/cmd_vel") == "/cmd_vel"
    assert body_lint.ros_name(" scan ") == "/scan"


@pytest.mark.parametrize("claim, code_value, same", [
    (0.2032, 0.2032000000001, True), (0.2032, 0.2033, False), (0.5, 1, False), (10.0, 10, True),
    (10, 10, True), (10, 10.0, None), (True, True, True), (True, 1, None), (1, True, None),
    ("a", "a", True), ("a", "b", False), ("a", 1, None),
])
def test_value_comparison_by_type(claim, code_value, same):
    """same: True equal, False same type but different, None different type (never a match)."""
    assert body_lint.compare(claim, code_value) is same


def test_note_references_parse_files_and_bare_lines():
    note = "start.launch.py:26-30 defines it, but :50 leaves it out; see sketch.ino:42 and pkg.x.name"
    assert body_lint.note_refs(note) == (("start.launch.py", 26, 30), ("start.launch.py", 50, 50),
                                         ("sketch.ino", 42, 42))
    assert body_lint.note_refs("ASSUMED: 0.15-12 m, 2026-11-14") == ()


# ------------------------------------------------------------------------- the real tree (when indexed)


def real_index_ready(robot_id):
    if not (REPO / "knowledge" / "index" / f"{robot_id}.json").is_file():
        pytest.skip(f"knowledge/index/{robot_id}.json not built (W1's index)")
    try:
        import hive_agent.knowledge.index  # noqa: F401
    except ImportError as exc:
        pytest.skip(f"hive_agent.knowledge.index not importable: {exc}")


def real_copy(tmp_path):
    root = tmp_path / "agent"
    shutil.copytree(REPO / "robots", root / "robots")
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    for part in ("index", "emulated", "observed"):
        if (REPO / "knowledge" / part).is_dir():
            shutil.copytree(REPO / "knowledge" / part, root / "knowledge" / part)
    return root


def test_real_lidar_body_lints_clean_and_a_wrong_wheel_base_fails(tmp_path, capsys):
    real_index_ready("lidar_01")
    env = {"HIVE_FLEET": "laptop", **({"HIVE": os.environ["HIVE"]} if os.environ.get("HIVE") else {})}
    root = real_copy(tmp_path)
    code = body_lint.main(["--root", str(root), "lidar_01"], environ=env)
    out = capsys.readouterr().out.splitlines()
    assert code == 0 and fails(out) == [], "\n".join(out)
    path = root / "robots" / "lidar_01.yaml"
    text = path.read_text(encoding="utf-8")
    assert text.count("value: 0.2032") == 1
    path.write_text(text.replace("value: 0.2032", "value: 0.25"), encoding="utf-8")
    code = body_lint.main(["--root", str(root), "lidar_01"], environ=env)
    out = capsys.readouterr().out.splitlines()
    line = assert_one_fail(code, out, "lidar_01", "drive.wheel_base_m")
    assert "src/esp_bridge/esp_bridge/motor_commands.py:32 declares 0.2032" in line and "body says 0.25" in line


def test_real_cli_runs_from_any_directory(tmp_path):
    real_index_ready("lidar_01")
    result = subprocess.run([sys.executable, str(REPO / "scripts" / "body_lint.py"), "--profile", "laptop",
                             "lidar_01"], cwd=tmp_path, capture_output=True, text=True, timeout=120,
                            env={**os.environ, "HIVE_FLEET": "laptop"})
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1].startswith("BODY LINT: OK (1 robots, ")
