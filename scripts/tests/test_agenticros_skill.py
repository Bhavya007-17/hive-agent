"""Tests for agenticros/skills/hive-rc/package.json, the local AgenticROS skill package (no code, a manifest only).

Falsification first: the manifest checker below and the built core's own CapabilitySchema each reject
deliberately bad manifests before they approve the real one. The checks that use the build of
agenticros/build.sh (node + the patched @corebrum/core) skip with the reason when that build is missing.
The node helpers here are shared with test_gen_agenticros_config.py.
"""
import copy
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import car_params
import fleet
from hive_car_stack import guard_core

REPO = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO / "agenticros" / "skills" / "hive-rc"
MANIFEST = SKILL_DIR / "package.json"
SYNAPSE_REWRITE = re.compile(r"^/([^/]+)/cmd_vel$", re.IGNORECASE)  # synapse-claude-code/src/tools.ts:1375
CODE_KEYS = ("main", "module", "exports", "bin", "scripts", "dependencies", "files")


# ---------------------------------------------------------------- the build of step 1, through node


def agenticros_home():
    return Path(os.environ.get("AGENTICROS_HOME") or Path.home() / ".hive-agenticros")


def built_core():
    """(node binary, core dist/index.js), or pytest.skip with the reason when the build is missing."""
    home = agenticros_home()
    core = home / "synapse" / "packages" / "core" / "dist" / "index.js"
    stamp = home / "build.json"
    if not (core.is_file() and stamp.is_file()):
        pytest.skip(f"no AgenticROS build at {home} (run agenticros/build.sh): {core} or {stamp} missing")
    nvm_node = Path.home() / ".nvm" / "versions" / "node" / json.loads(stamp.read_text())["node"] / "bin" / "node"
    node = str(nvm_node) if nvm_node.is_file() else shutil.which("node")
    if node is None:
        pytest.skip(f"node not found ({nvm_node} missing and no node on PATH)")
    return node, core


def run_core(script, *args, cwd=REPO):
    """Run an ES module snippet that gets `core` (the built @corebrum/core) and argv; returns its JSON stdout.

    The working directory is the repo root (skillPaths are relative to it); HOME is an empty directory, so no
    ~/.synapse file (fleet.json, places, skills cache) can take part.
    """
    node, core = built_core()
    prelude = ('import { pathToFileURL } from "node:url";\n'
               'const [coreIndex, ...argv] = process.argv.slice(1);\n'
               'const core = await import(pathToFileURL(coreIndex).href);\n')
    with tempfile.TemporaryDirectory() as home:
        result = subprocess.run([node, "--input-type=module", "-e", prelude + script, str(core), *args],
                                cwd=cwd, env={"PATH": "/usr/bin:/bin", "HOME": home},
                                capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


SCHEMA_CHECK = """
const issues = (r) => r.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`);
const out = JSON.parse(argv[0]).map((cap) => {
  const r = core.CapabilitySchema.safeParse(cap);
  return r.success ? { ok: true } : { ok: false, issues: issues(r) };
});
console.log(JSON.stringify(out));
"""

LOADER_CHECK = """
const caps = core.readSkillCapabilities(core.parseConfig({ skillPaths: JSON.parse(argv[0]) }));
console.log(JSON.stringify(caps));
"""


# ---------------------------------------------------------------- the manifest checker


def load_strict_json(path):
    def pairs(items):
        keys = [k for k, _ in items]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        assert not duplicates, f"{path}: duplicate keys {duplicates}"
        return dict(items)

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs)


def gripper_stream():
    """The (topic, type) every gripper car of the laptop fleet declares; they must agree."""
    data = fleet.load_fleet(REPO / "fleet.laptop.yaml")
    params = [car_params.resolve(REPO, r["id"], "laptop") for r in data["robots"]]
    streams = {(p["topics"]["gripper"], p["types"]["gripper"]) for p in params if "gripper" in p["features"]}
    assert len(streams) == 1, streams
    return streams.pop()


def wanted():
    gripper_topic, gripper_type = gripper_stream()
    return {
        "timed_move": {"verb": "move", "requires": ["base"], "interruptible": False, "blocks_base": True,
                       "implementation": {"kind": "external_ros_node", "topic": guard_core.TIMED_TOPIC,
                                          "msg_type": "std_msgs/msg/String"}},
        "gripper_set": {"verb": "grip", "requires": ["gripper"], "interruptible": False, "blocks_base": None,
                        "implementation": {"kind": "external_ros_node", "topic": gripper_topic,
                                           "msg_type": gripper_type}},
        # A6: Nav2 and slam_toolbox on the agent machine, in the car's domain (the phase's exact names and types).
        # A10: a tracked car has no lidar of its own (Synapse drops a capability whose requires the profile's features
        # miss), so nav_goal needs only the base and path_check nothing; the body bindings and the allowlist gate them
        "nav_goal": {"verb": "navigate", "requires": ["base"], "interruptible": True, "blocks_base": True,
                     "implementation": {"kind": "external_ros_node", "action": "navigate_to_pose",
                                        "msg_type": "nav2_msgs/action/NavigateToPose"}},
        "path_check": {"verb": "plan", "requires": [], "interruptible": True, "blocks_base": False,
                       "implementation": {"kind": "external_ros_node", "action": "compute_path_to_pose",
                                          "msg_type": "nav2_msgs/action/ComputePathToPose"}},
        "save_map": {"verb": "save", "requires": ["lidar"], "interruptible": False, "blocks_base": None,
                     "implementation": {"kind": "external_ros_node", "service": "/slam_toolbox/save_map",
                                        "msg_type": "slam_toolbox/srv/SaveMap"}},
        # B3: the behaviour node's start service on the agent machine (it streams to the guard's nav input)
        "behavior": {"verb": "move", "requires": ["base"], "interruptible": True, "blocks_base": True,
                     "implementation": {"kind": "external_ros_node", "service": "/hive/behavior/start",
                                        "msg_type": "hive_interfaces/srv/FleetControl"}},
    }


# An action or service capability takes its whole goal / request as one object input (external-capability.ts:57-66)
REQUEST_INPUT = {"action": "goal", "service": "request"}


def _request_problems(cid, cap, kind):
    key = REQUEST_INPUT[kind]
    problems = [] if f'"{key}"' in cap.get("description", "") else [
        f'{cid}: the description must tell a mission step to pass "{key}"']
    if ((cap.get("inputs") or {}).get(key) or {}).get("type") != "object":
        problems.append(f"{cid}: inputs.{key} must be an object input")
    return problems


def capability_problems(cap, want):
    cid = cap.get("id")
    problems = [f"{cid}: {key} must be {value!r}, got {cap.get(key)!r}"
                for key, value in want.items() if cap.get(key) != value]
    impl = cap.get("implementation") or {}
    for kind in REQUEST_INPUT:
        if kind in impl:
            return problems + _request_problems(cid, cap, kind)
    topic = impl.get("topic") or ""
    if topic == "/cmd_vel" or SYNAPSE_REWRITE.match(topic):
        problems.append(f"{cid}: topic {topic!r} is a car command topic or matches Synapse's cmd_vel rewrite")
    inputs = cap.get("inputs") or {}
    if '"mode": "publish"' not in cap.get("description", ""):
        problems.append(f'{cid}: the description must tell a mission step to pass "mode": "publish"')
    if "publish" not in (inputs.get("mode") or {}).get("description", ""):
        problems.append(f"{cid}: inputs.mode must say that the value is publish")
    if (inputs.get("message") or {}).get("type") != "object" or "data" not in inputs["message"].get("description", ""):
        problems.append(f"{cid}: inputs.message must be an object input that names its data field")
    return problems


def manifest_problems(pkg):
    """Problems of the hive-rc manifest; empty when it is the package the task asks for."""
    problems = [f"{key}: the skill package carries no code" for key in CODE_KEYS if key in pkg]
    if pkg.get("private") is not True:
        problems.append("private must be true")
    synapse = pkg.get("synapse") if isinstance(pkg.get("synapse"), dict) else {}
    if synapse.get("id") != "hive-rc":
        problems.append(f"synapse.id must be 'hive-rc', got {synapse.get('id')!r}")
    caps = {c.get("id"): c for c in synapse.get("capabilities", []) if isinstance(c, dict)}
    want = wanted()
    if sorted(caps) != sorted(want):
        problems.append(f"capability ids must be {sorted(want)}, got {sorted(caps)}")
    return problems + [p for cid in want if cid in caps for p in capability_problems(caps[cid], want[cid])]


def real_manifest():
    return load_strict_json(MANIFEST)


def broken(change):
    pkg = copy.deepcopy(real_manifest())
    change(pkg)
    return pkg


def cap(pkg, cid):
    return next(c for c in pkg["synapse"]["capabilities"] if c["id"] == cid)


BREAKS = [
    pytest.param(lambda p: p.update(main="dist/index.js"), "main: the skill package carries no code", id="main"),
    pytest.param(lambda p: p.update(private=False), "private must be true", id="not_private"),
    pytest.param(lambda p: p["synapse"].update(id="hive_rc"), "synapse.id must be 'hive-rc'", id="wrong_id"),
    pytest.param(lambda p: p["synapse"]["capabilities"].pop(), "capability ids must be", id="capability_missing"),
    pytest.param(lambda p: cap(p, "timed_move")["implementation"].update(topic="/cmd_vel"),
                 "is a car command topic", id="topic_cmd_vel"),
    pytest.param(lambda p: cap(p, "timed_move")["implementation"].update(topic="/hive/cmd_vel"),
                 "matches Synapse's cmd_vel rewrite", id="topic_rewritten"),
    pytest.param(lambda p: cap(p, "timed_move").update(requires=[]), "timed_move: requires must be ['base']",
                 id="requires_dropped"),
    pytest.param(lambda p: cap(p, "timed_move").update(interruptible=True), "timed_move: interruptible must be False",
                 id="interruptible"),
    pytest.param(lambda p: cap(p, "gripper_set")["implementation"].update(msg_type="std_msgs/msg/String"),
                 "gripper_set: implementation must be", id="gripper_type"),
    pytest.param(lambda p: cap(p, "gripper_set").update(blocks_base=True), "gripper_set: blocks_base must be None",
                 id="gripper_blocks_base"),
    pytest.param(lambda p: cap(p, "gripper_set").update(description="Open or close the gripper."),
                 'gripper_set: the description must tell a mission step to pass "mode": "publish"',
                 id="no_publish_hint"),
    pytest.param(lambda p: cap(p, "timed_move")["inputs"].pop("mode"), "timed_move: inputs.mode must say",
                 id="no_mode_input"),
    pytest.param(lambda p: cap(p, "nav_goal").update(interruptible=False), "nav_goal: interruptible must be True",
                 id="nav_not_interruptible"),
    pytest.param(lambda p: cap(p, "nav_goal")["implementation"].update(action="/navigate_to_place"),
                 "nav_goal: implementation must be", id="nav_wrong_action"),
    pytest.param(lambda p: cap(p, "nav_goal").update(requires=["base", "lidar"]), "nav_goal: requires must be",
                 id="nav_requires_lidar"),  # A10: would hide nav_goal from the sensorless tracked car
    pytest.param(lambda p: cap(p, "nav_goal").update(requires=[]), "nav_goal: requires must be", id="nav_no_base"),
    pytest.param(lambda p: cap(p, "path_check").update(requires=["lidar"]), "path_check: requires must be",
                 id="path_requires_lidar"),
    pytest.param(lambda p: cap(p, "path_check").update(blocks_base=True), "path_check: blocks_base must be False",
                 id="path_blocks_base"),
    pytest.param(lambda p: cap(p, "path_check")["inputs"].pop("goal"), "path_check: inputs.goal must be",
                 id="path_no_goal_input"),
    pytest.param(lambda p: cap(p, "save_map").update(description="Save the map."),
                 'save_map: the description must tell a mission step to pass "request"', id="save_no_request_hint"),
    pytest.param(lambda p: cap(p, "save_map")["implementation"].update(msg_type="nav2_msgs/srv/SaveMap"),
                 "save_map: implementation must be", id="save_wrong_type"),
]


@pytest.mark.parametrize("change, expect", BREAKS)
def test_manifest_checker_rejects(change, expect):
    problems = manifest_problems(broken(change))
    print("REJECTED: " + " | ".join(problems))
    assert any(expect in p for p in problems), problems


def test_duplicate_key_rejected(tmp_path):
    path = tmp_path / "package.json"
    path.write_text('{"name": "hive-rc", "private": true, "private": false}', encoding="utf-8")
    with pytest.raises(AssertionError, match="duplicate keys"):
        load_strict_json(path)


def test_built_schema_rejects_bad_capabilities():
    bad = [{**cap(real_manifest(), "timed_move"), "inputs": {"target": "string"}},
           {**cap(real_manifest(), "gripper_set"), "id": ""},
           {**cap(real_manifest(), "gripper_set"), "requires": "gripper"}]
    results = run_core(SCHEMA_CHECK, json.dumps(bad))
    print("REJECTED: " + json.dumps(results))
    assert [r["ok"] for r in results] == [False, False, False]
    assert any(i.startswith("inputs.target:") for i in results[0]["issues"])


def test_skill_path_must_be_the_package_directory():
    assert run_core(LOADER_CHECK, json.dumps(["agenticros/skills"])) == []


# ---------------------------------------------------------------- acceptance (after the rejections)


def test_real_manifest_is_the_package_asked_for():
    assert manifest_problems(real_manifest()) == []
    assert sorted(p.name for p in SKILL_DIR.iterdir()) == ["package.json"]


def test_real_capabilities_pass_the_built_schema():
    caps = real_manifest()["synapse"]["capabilities"]
    assert run_core(SCHEMA_CHECK, json.dumps(caps)) == [{"ok": True}] * len(wanted())


def test_built_loader_reads_the_package_from_its_directory():
    caps = run_core(LOADER_CHECK, json.dumps(["agenticros/skills/hive-rc"]))
    assert [c["id"] for c in caps] == ["timed_move", "gripper_set", "nav_goal", "path_check", "save_map", "behavior"]
    want = wanted()
    for loaded in caps:
        assert loaded["source"] == {"kind": "skill", "skillId": "hive-rc", "package": "hive-rc", "path": str(SKILL_DIR)}
        assert loaded["implementation"] == want[loaded["id"]]["implementation"]
        assert loaded["requires"] == want[loaded["id"]]["requires"]
