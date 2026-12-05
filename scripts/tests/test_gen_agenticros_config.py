"""Tests for scripts/gen_agenticros_config.py: one generated AgenticROS config per car (COMMON contract C1).

Falsification first: the config gate (config_problems) rejects hand-made bad documents, --check rejects a
hand-edited, a missing and a stray config on a temp root, the generator refuses cars it cannot generate, and the
built core's own parseConfig rejects configs with a wrong type; only then are the real configs accepted. The
node checks use the build of agenticros/build.sh and skip with the reason when it is missing.
"""
import copy
import json
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import car_params
import gen_agenticros_config as gen
from hive_agent.body import AGENTICROS_CAPABILITIES
from hive_agent.body import schema
from hive_car_stack import guard_core
from test_agenticros_skill import run_core

REPO = Path(__file__).resolve().parents[2]
GEN_PY = REPO / "scripts" / "gen_agenticros_config.py"
ROBOT_IDS = ("camera_01", "lidar_01", "gripper_01")
EXCLUDED = ("drive_base", "publish_topic", "navigate_to_place", "measure_depth", "save_place", "list_places")
ALLOWLIST = ["gripper_set", "list_topics", "subscribe_once", "take_snapshot", "timed_move"]
NAV = ["nav_goal", "path_check", "save_map"]  # A6: only a body with localization slam
TRACKED_NAV = ["nav_goal", "path_check"]  # A10: a tracked body has no map of its own to save
SAFETY = {"maxAngularVelocity": 2.5, "maxLinearVelocity": 0.3}
# A6: the laptop arena's boundary (arena/arena.laptop.yaml); the SLAM map frame is the arena frame (A10: a tracked
# car's map frame is its observer's)
FENCE = {"xMax": 4.0, "xMin": 0.0, "yMax": 3.0, "yMin": 0.0}
SYNAPSE_REWRITE = re.compile(r"^/([^/]+)/cmd_vel$", re.IGNORECASE)  # synapse-claude-code/src/tools.ts:1375


def expected(robot_id, port, features, bindings, camera="", nav=(), extra=()):
    robot = {"cameraTopic": camera, "capabilities": sorted(ALLOWLIST + list(nav) + list(extra)), "default": True,
             "id": robot_id, "kind": "rover", "name": robot_id, "namespace": "",
             "profile": {"bindings": bindings, "features": features, "schema": "synapse.profile.v1"},
             "safety": {**SAFETY, "workspaceLimits": FENCE} if nav else SAFETY}
    return {
        "robot": {"cameraTopic": camera, "name": robot_id, "namespace": ""},
        "robots": [robot],
        "rosbridge": {"reconnect": True, "reconnectInterval": 3000, "url": f"ws://127.0.0.1:{port}"},
        "safety": SAFETY,
        "skillPaths": ["agenticros/skills/hive-rc"],
        "teleop": {"cmdVelTopic": "/hive/cmd_vel_in"},
        "transport": {"mode": "rosbridge"},
    }


EXPECTED = {
    "camera_01": expected("camera_01", 9091, ["base", "camera"],
                          {"camera.rgb": "/camera/camera/color/image_raw", "cmd_vel": "/hive/cmd_vel_in"},
                          camera="/camera/camera/color/image_raw", extra=["behavior"]),  # B3: the behavior primitive
    "lidar_01": expected("lidar_01", 9092, ["base", "lidar"], {"cmd_vel": "/hive/cmd_vel_in", "lidar": "/scan"},
                         nav=NAV),
    "gripper_01": expected("gripper_01", 9093, ["base", "gripper"], {"cmd_vel": "/hive/cmd_vel_in"},
                           nav=TRACKED_NAV),
}
# What the built core advertises per car: builtins first (capabilities.ts:101-222 order), then the skill's.
EXPECTED_CAPABILITIES = {
    "camera_01": ["take_snapshot", "list_topics", "subscribe_once", "timed_move", "behavior"],
    "lidar_01": ["list_topics", "subscribe_once", "timed_move", "nav_goal", "path_check", "save_map"],
    # A10: the tracked car has no lidar: the built core advertises nav_goal and path_check only because their requires
    # no longer name it (agenticros/skills/hive-rc/package.json)
    "gripper_01": ["list_topics", "subscribe_once", "timed_move", "gripper_set", "nav_goal", "path_check"],
}
# Per config file, with the built core: parseConfig; the keys it dropped (its zod schemas strip unknown keys
# silently, so a misspelt key would just vanish); the cmd_vel binding; the teleop fallback exactly as
# find-object.ts:337-346 / follow-me/loop.ts:324-333 / depth-loop.ts:415-424 compute it (before the robot<uuid>
# rewrite, which `rewritten` tests); the advertised capability ids; the reason drive_base is unavailable.
CONFIG_CHECK = """
const fs = await import("node:fs");
const lost = (doc, parsed, path) => doc === null || typeof doc !== "object" ? [] : Object.keys(doc).flatMap((k) => {
  const at = Array.isArray(doc) ? `${path}[${k}]` : `${path}.${k}`;
  return parsed !== null && typeof parsed === "object" && k in parsed ? lost(doc[k], parsed[k], at) : [at];
});
const out = [];
for (const path of argv) {
  try {
    const doc = JSON.parse(fs.readFileSync(path, "utf8"));
    const cfg = core.parseConfig(doc);
    const robot = core.resolveRobot(cfg);
    const raw = (cfg.teleop?.cmdVelTopic ?? "").trim() || "/cmd_vel";
    const fallback = core.toNamespacedTopic(robot.namespace, raw);
    out.push({
      ok: true,
      stripped: lost(doc, cfg, "$"),
      teleop: cfg.teleop.cmdVelTopic,
      binding: core.resolveBinding(robot, "cmd_vel", { cmdVelTopic: cfg.teleop.cmdVelTopic }),
      fallback,
      rewritten: /^\\/([^/]+)\\/cmd_vel$/i.test(fallback),
      capabilities: core.listCapabilitiesForRobot(cfg).map((c) => c.id),
      driveBase: core.capabilityUnavailableMessage(cfg, robot.id, "drive_base") ?? null,
      mobileBase: core.robotHasMobileBase(robot),
    });
  } catch (err) {
    out.push({ ok: false, error: err instanceof Error ? err.message : String(err) });
  }
}
console.log(JSON.stringify(out));
"""


# ---------------------------------------------------------------- temp roots


def copy_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    shutil.copytree(REPO / "robots", root / "robots")
    shutil.copytree(REPO / "arena", root / "arena")  # A6: a slam robot's workspaceLimits = the arena boundary
    return root


def edit_yaml(path, change):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text(yaml.safe_dump(change(data), sort_keys=False), encoding="utf-8")


def config_dir(root, profile="laptop"):
    return root / "agenticros" / "configs" / profile


def run_main(capsys, *argv):
    code = gen.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def show(capsys, text):
    """Print evidence to the real stdout (a plain print would land in the next run_main's capture)."""
    with capsys.disabled():
        print(text)


def generated(robot_id, root=REPO):
    return gen.build_config(car_params.resolve(root, robot_id, "laptop"))


def patch_facts(monkeypatch, extra):
    real = car_params.body.resolved_facts

    def resolved_facts(loaded, for_emulator=False):
        return {**real(loaded, for_emulator=for_emulator), **extra}

    monkeypatch.setattr(car_params.body, "resolved_facts", resolved_facts)


def strings(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for item in value.values() for s in strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in strings(item)]
    return []


# ---------------------------------------------------------------- the config gate: rejections


def mutated(robot_id, change):
    config = copy.deepcopy(generated(robot_id))
    change(config)
    return config


GATE_BREAKS = [
    pytest.param(lambda c: c["robots"][0]["profile"]["bindings"].update(cmd_vel="/cmd_vel"),
                 "$.robots[0].profile.bindings.cmd_vel '/cmd_vel' is the car's command topic '/cmd_vel'",
                 id="binding_is_car"),
    pytest.param(lambda c: c["robots"][0]["profile"]["bindings"].update(odom="/cmd_vel"),
                 "$.robots[0].profile.bindings.odom '/cmd_vel' is the car's command topic", id="other_binding_is_car"),
    pytest.param(lambda c: c.update(teleop={"cmdVelTopic": "/cmd_vel"}),
                 "$.teleop.cmdVelTopic '/cmd_vel' is the car's command topic", id="teleop_is_car"),
    pytest.param(lambda c: c.pop("teleop"), "teleop.cmdVelTopic is missing or empty", id="teleop_missing"),
    pytest.param(lambda c: c.update(teleop={"cmdVelTopic": "  "}), "teleop.cmdVelTopic is missing or empty",
                 id="teleop_blank"),
    pytest.param(lambda c: c.update(teleop={"cmdVelTopic": "/robot/cmd_vel"}),
                 "teleop.cmdVelTopic must be the guard's direct input '/hive/cmd_vel_in'", id="teleop_elsewhere"),
    pytest.param(lambda c: c["robots"][0]["profile"]["bindings"].pop("cmd_vel"),
                 "bindings.cmd_vel must be the guard's direct input", id="binding_missing"),
    pytest.param(lambda c: c["robots"][0].update(cameraTopic="/cmd_vel"), "$.robots[0].cameraTopic '/cmd_vel' is the",
                 id="camera_is_car"),
    pytest.param(lambda c: c["robots"][0]["capabilities"].append("drive_base"),
                 "capabilities must not list drive_base", id="drive_base_listed"),
    pytest.param(lambda c: c["robots"][0]["capabilities"].append("publish_topic"),
                 "capabilities must not list publish_topic", id="publish_topic_listed"),
    pytest.param(lambda c: c["robots"][0].pop("capabilities"), "robots[0].capabilities must be a list",
                 id="allowlist_missing"),
    pytest.param(lambda c: c["robots"].append(copy.deepcopy(c["robots"][0])), "robots must hold exactly one robot",
                 id="two_robots"),
    pytest.param(lambda c: c["robots"][0]["safety"].pop("workspaceLimits"),
                 "robots[0].safety.workspaceLimits must be the arena boundary", id="fence_missing"),
    pytest.param(lambda c: c["robots"][0]["safety"]["workspaceLimits"].update(xMax=40.0),
                 "robots[0].safety.workspaceLimits must be the arena boundary", id="fence_wider"),
    pytest.param(lambda c: c["robots"][0]["capabilities"].remove("nav_goal"), "robots[0].capabilities must be",
                 id="nav_goal_missing"),
]


def test_gate_rejects_nav_capabilities_on_a_robot_without_slam():
    params = car_params.resolve(REPO, "camera_01", "laptop")
    config = mutated("camera_01", lambda c: c["robots"][0]["capabilities"].extend(NAV))
    problems = gen.config_problems(config, params)
    print("REJECTED: " + " | ".join(problems))
    assert any("robots[0].capabilities must be" in p for p in problems), problems
    fenced = mutated("camera_01", lambda c: c["robots"][0]["safety"].update(workspaceLimits=FENCE))
    problems = gen.config_problems(fenced, params)
    assert any("workspaceLimits only on a robot with localization slam or tracked" in p for p in problems), problems


def test_gate_rejects_save_map_and_a_missing_fence_on_a_tracked_robot():
    """A10: a tracked car gets nav_goal and path_check (fenced like a slam car), never save_map."""
    params = car_params.resolve(REPO, "gripper_01", "laptop")
    assert params["localization"] == "tracked"
    with_save = mutated("gripper_01", lambda c: c["robots"][0]["capabilities"].append("save_map"))
    problems = gen.config_problems(with_save, params)
    print("REJECTED: " + " | ".join(problems))
    assert any("robots[0].capabilities must be" in p for p in problems), problems
    unfenced = mutated("gripper_01", lambda c: c["robots"][0]["safety"].pop("workspaceLimits"))
    problems = gen.config_problems(unfenced, params)
    print("REJECTED: " + " | ".join(problems))
    assert any("workspaceLimits must be the arena boundary" in p for p in problems), problems
    assert gen.config_problems(generated("gripper_01"), params) == []
    with pytest.raises(gen.ConfigError) as excinfo:
        gen.build_config(car_params.resolve(REPO, "gripper_01", "laptop", fence=False))
    assert "localization tracked without a resolved workspace" in str(excinfo.value)


def test_generator_refuses_a_slam_robot_without_an_arena_boundary(tmp_path, capsys):
    root = copy_root(tmp_path)
    edit_yaml(root / "arena" / "arena.laptop.yaml", lambda d: {k: v for k, v in d.items() if k != "boundary"})
    code, _, err = run_main(capsys, "--root", str(root), "--profile", "laptop", "--stdout", "lidar_01")
    show(capsys, err)
    assert code == 1 and "boundary" in err


def test_build_refuses_a_slam_robot_resolved_without_its_fence():
    # car_params.resolve(..., fence=False) is for the guard only: its document never becomes a Synapse config
    params = car_params.resolve(REPO, "lidar_01", "laptop", fence=False)
    with pytest.raises(gen.ConfigError) as excinfo:
        gen.build_config(params)
    print("REJECTED: " + str(excinfo.value))
    assert "localization slam without a resolved workspace" in str(excinfo.value)


@pytest.mark.parametrize("change, expect", GATE_BREAKS)
def test_gate_rejects(change, expect):
    params = car_params.resolve(REPO, "lidar_01", "laptop")
    problems = gen.config_problems(mutated("lidar_01", change), params)
    print("REJECTED: " + " | ".join(problems))
    assert any(expect in p for p in problems), problems


def test_gate_walks_the_whole_document():
    params = car_params.resolve(REPO, "lidar_01", "laptop")
    config = mutated("lidar_01", lambda c: c.update(extra={"deep": [{"x": ["/cmd_vel"]}]}))
    assert gen.config_problems(config, params) == [
        "$.extra.deep[0].x[0] '/cmd_vel' is the car's command topic '/cmd_vel' once normalized as Synapse does "
        "(core/src/topic-utils.ts:21-24)"]


# Spellings Synapse takes for a command topic: normalizeTopic strips leading and trailing slashes
# (core/src/topic-utils.ts:21-24); a last segment cmd_vel in any case is a command topic
# (core/src/cmd-vel-twist.ts:8-11); ros2_publish rewrites /<segment>/cmd_vel
# (synapse-claude-code/src/tools.ts:1374-1380).
SPELLINGS = ["cmd_vel", "/cmd_vel/", "//cmd_vel", "/CMD_VEL", "/robot_a/cmd_vel"]
PLACES = [
    pytest.param(lambda c, s: c["robots"][0]["profile"]["bindings"].update(odom=s), "$.robots[0].profile.bindings.odom",
                 id="binding"),
    pytest.param(lambda c, s: c["robots"][0].update(cameraTopic=s), "$.robots[0].cameraTopic", id="robots_camera"),
    pytest.param(lambda c, s: c["robot"].update(cameraTopic=s), "$.robot.cameraTopic", id="robot_camera"),
    pytest.param(lambda c, s: c["skillPaths"].append(s), "$.skillPaths[1]", id="skill_path"),
    pytest.param(lambda c, s: c.update(extra={"deep": [{"x": s}]}), "$.extra.deep[0].x", id="nested"),
]


@pytest.mark.parametrize("place, path", PLACES)
@pytest.mark.parametrize("spelling", SPELLINGS)
def test_gate_rejects_every_spelling_of_a_command_topic(spelling, place, path):
    params = car_params.resolve(REPO, "lidar_01", "laptop")
    problems = gen.config_problems(mutated("lidar_01", lambda c: place(c, spelling)), params)
    print("REJECTED: " + " | ".join(problems))
    assert [p for p in problems if p.startswith(f"{path} {spelling!r} ")] != [], problems


@pytest.mark.parametrize("place, path", PLACES)
@pytest.mark.parametrize("topic", [guard_core.DIRECT_TOPIC, guard_core.TIMED_TOPIC, "/scan_cmd_vel", "/cmd_vel_x"])
def test_gate_accepts_topics_that_only_contain_cmd_vel(topic, place, path):
    params = car_params.resolve(REPO, "lidar_01", "laptop")
    assert gen.config_problems(mutated("lidar_01", lambda c: place(c, topic)), params) == []


def test_generator_refuses_a_car_whose_command_topic_lands_in_the_config(monkeypatch):
    patch_facts(monkeypatch, {"drive.cmd_topic": {"value": "/hive/cmd_vel_in", "evidence": "declared", "source": "x",
                                                  "note": None}})
    with pytest.raises(gen.ConfigError) as excinfo:
        generated("lidar_01")
    print("REJECTED: " + str(excinfo.value))
    assert "$.teleop.cmdVelTopic '/hive/cmd_vel_in' is the car's command topic '/hive/cmd_vel_in'" in str(excinfo.value)


# ---------------------------------------------------------------- --check and writes: rejections (temp root)


def written_root(tmp_path, capsys):
    root = copy_root(tmp_path)
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop")
    assert code == 0, out
    return root


def test_check_rejects_a_hand_edited_config(tmp_path, capsys):
    root = written_root(tmp_path, capsys)
    path = config_dir(root) / "camera_01.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"maxLinearVelocity": 0.3', '"maxLinearVelocity": 0.5',
                                                             1), encoding="utf-8")
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    show(capsys, out)
    assert code == 1
    assert "FAIL  differs: agenticros/configs/laptop/camera_01.json" in out
    assert re.search(r'^-\s+"maxLinearVelocity": 0\.5$', out, re.MULTILINE)  # on disk
    assert re.search(r'^\+\s+"maxLinearVelocity": 0\.3$', out, re.MULTILINE)  # generated
    assert out.rstrip().endswith("CONFIG CHECK: FAIL (1 problems; 5 checked, 0 skipped)")


def test_check_rejects_a_missing_config(tmp_path, capsys):
    root = written_root(tmp_path, capsys)
    (config_dir(root) / "lidar_01.json").unlink()
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    show(capsys, out)
    assert code == 1 and "FAIL  missing: agenticros/configs/laptop/lidar_01.json" in out


@pytest.mark.parametrize("name", ["tank_07.json", "notes.txt", ".hidden", "lidar_01.peer.json"])
def test_check_rejects_a_stray_file(tmp_path, capsys, name):
    root = written_root(tmp_path, capsys)
    (config_dir(root) / name).write_text("{}\n", encoding="utf-8")
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    show(capsys, out)
    assert code == 1 and f"FAIL  stray: agenticros/configs/laptop/{name}" in out


def test_check_without_the_directory_reports_every_config_missing(tmp_path, capsys):
    code, out, _ = run_main(capsys, "--root", str(copy_root(tmp_path)), "--profile", "laptop", "--check")
    assert code == 1 and out.count("FAIL  missing:") == 5


def test_generator_refuses_a_robot_whose_body_has_no_caps(tmp_path, capsys):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "gripper_01.yaml", lambda d: {k: v for k, v in d.items() if k != "safety"})
    code, out, err = run_main(capsys, "--root", str(root), "--profile", "laptop")
    show(capsys, out + err)
    assert code == 1
    assert "gripper_01 not generated: " in err and "gripper_01.yaml: missing key 'safety'" in err
    assert sorted(p.name for p in config_dir(root).iterdir()) == ["camera_01.json", "lidar_01.json", "sim_amr_01.json"]
    code, out, err = run_main(capsys, "--root", str(root), "--profile", "laptop", "--stdout", "gripper_01")
    assert code == 1 and out == "" and "missing key 'safety'" in err


def test_kind_and_safety_come_from_the_body(tmp_path):
    root = copy_root(tmp_path)
    edit_yaml(root / "robots" / "lidar_01.yaml", lambda d: {**d, "agenticros": {**d["agenticros"], "kind": "amr"},
                                                            "safety": {**d["safety"], "v_max_mps": 0.25}})
    robot = generated("lidar_01", root)["robots"][0]
    assert robot["kind"] == "amr" and robot["safety"] == {"maxAngularVelocity": 2.5, "maxLinearVelocity": 0.25,
                                                          "workspaceLimits": FENCE}
    assert generated("camera_01", root)["robots"][0]["safety"] == SAFETY


def test_the_body_schema_allows_exactly_the_allowlist():
    """agenticros.capabilities of a body is a subset of what the generator can put in a config."""
    assert gen.ALLOWLIST == tuple(ALLOWLIST) and gen.NAV_CAPABILITIES == tuple(NAV)
    # A10: each method's nav capabilities are the primitives the body schema binds on it
    assert {m: list(c) for m, c in gen.NAV_BY_METHOD.items()} == {"slam": NAV, "tracked": TRACKED_NAV}
    assert all(schema.binding_of(p, m).localization == m for m, caps in gen.NAV_BY_METHOD.items() for p in caps)
    assert gen.BEHAVIOR_CAPABILITIES == ("behavior",)  # B3: a body with the behavior primitive
    assert AGENTICROS_CAPABILITIES == tuple(sorted(ALLOWLIST + NAV + ["behavior"]))


def test_write_refuses_desktop_placeholders_and_check_skips_them(tmp_path, capsys):
    root = copy_root(tmp_path)  # every robot a placeholder, whatever the real desktop file has filled in
    edit_yaml(root / "fleet.desktop.yaml", lambda d: {**d, "robots": [{**r, "ip": None, "placeholder": True}
                                                                       for r in d["robots"]]})
    code, out, err = run_main(capsys, "--root", str(root), "--profile", "desktop")
    show(capsys, out + err)
    assert code == 1 and err.count("is a placeholder") == 4 and not config_dir(root, "desktop").exists()
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "desktop", "--check")
    show(capsys, out)
    assert code == 0 and out.count("skipped: ") == 4
    assert out.rstrip().endswith("CONFIG CHECK: OK (0 checked, 4 skipped)")


def test_check_rejects_a_file_of_a_robot_that_cannot_be_generated(tmp_path, capsys):
    root = copy_root(tmp_path)
    config_dir(root, "desktop").mkdir(parents=True)
    (config_dir(root, "desktop") / "lidar_01.json").write_text("{}\n", encoding="utf-8")
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "desktop", "--check")
    show(capsys, out)
    assert code == 1 and "FAIL  stale: agenticros/configs/desktop/lidar_01.json" in out


def test_write_reports_a_stray_file_and_keeps_it(tmp_path, capsys):
    root = written_root(tmp_path, capsys)
    (config_dir(root) / "tank_07.json").write_text("{}\n", encoding="utf-8")
    code, _, err = run_main(capsys, "--root", str(root), "--profile", "laptop")
    assert code == 1 and "stray: agenticros/configs/laptop/tank_07.json" in err
    assert (config_dir(root) / "tank_07.json").exists()


def test_invalid_fleet_refused(tmp_path, capsys):
    root = copy_root(tmp_path)
    edit_yaml(root / "fleet.laptop.yaml", lambda d: {**d, "hive_domain_id": 78})
    code, _, err = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    assert code == 1 and "hive_domain_id must be the integer 77" in err


def test_missing_fleet_file_refused(tmp_path, capsys):
    root = copy_root(tmp_path)
    (root / "fleet.laptop.yaml").unlink()
    code, out, err = run_main(capsys, "--root", str(root), "--profile", "laptop")
    assert code == 1 and out == "" and f"cannot read {root / 'fleet.laptop.yaml'}" in err
    assert not config_dir(root).exists()


def test_profile_without_hive_fleet_refused(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HIVE_FLEET", raising=False)
    code, _, err = run_main(capsys, "--root", str(copy_root(tmp_path)), "--check")
    assert code == 1 and "HIVE_FLEET is not set" in err


@pytest.mark.parametrize("argv", [["--check", "--stdout", "lidar_01"], ["--profile", "office"], ["--bogus"]],
                         ids=["check_and_stdout", "unknown_profile", "unknown_flag"])
def test_usage_error_exits_2(argv):
    result = subprocess.run([sys.executable, str(GEN_PY), *argv], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2, result.stderr


def written_docs(tmp_path, docs):
    paths = [tmp_path / name for name in docs]
    for path, doc in zip(paths, docs.values()):
        path.write_text(json.dumps(doc), encoding="utf-8")
    return [str(path) for path in paths]


def test_built_parse_config_rejects_wrong_types(tmp_path):
    good = generated("lidar_01")
    bad = {"v_string.json": {**good, "safety": {**good["safety"], "maxLinearVelocity": "0.3"}},
           "allowlist_string.json": {**good, "robots": [{**good["robots"][0], "capabilities": "timed_move"}]},
           "mode_unknown.json": {**good, "transport": {"mode": "bluetooth"}}}
    results = run_core(CONFIG_CHECK, *written_docs(tmp_path, bad))
    print("REJECTED: " + json.dumps(results))
    assert [r["ok"] for r in results] == [False, False, False]
    assert "maxLinearVelocity" in results[0]["error"] and "capabilities" in results[1]["error"]


def test_built_core_drops_unknown_keys_and_falls_back_to_the_literal_cmd_vel(tmp_path):
    good = generated("lidar_01")
    bad = {"no_teleop.json": {k: v for k, v in good.items() if k != "teleop"},
           "teleop_typo.json": {**good, "teleop": {"cmdVelTopik": gen.GUARD_DIRECT_TOPIC}},
           "unknown_key.json": {**good, "skillPath": [gen.SKILL_PATH]}}
    results = run_core(CONFIG_CHECK, *written_docs(tmp_path, bad))
    print("REJECTED: " + json.dumps(results))
    assert [(r["fallback"], r["stripped"]) for r in results] == [
        ("/cmd_vel", []), ("/cmd_vel", ["$.teleop.cmdVelTopik"]), ("/hive/cmd_vel_in", ["$.skillPath"])]


# ---------------------------------------------------------------- acceptance (after the rejections)


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_cars_generate_the_expected_config(robot_id):
    config = generated(robot_id)
    assert config == EXPECTED[robot_id]
    params = car_params.resolve(REPO, robot_id, "laptop")
    assert gen.config_problems(config, params) == []
    binding = config["robots"][0]["profile"]["bindings"]["cmd_vel"]
    assert binding == guard_core.DIRECT_TOPIC and binding != params["topics"]["cmd_vel"]
    assert params["topics"]["cmd_vel"] not in strings(config)
    assert not set(config["robots"][0]["capabilities"]) & set(EXCLUDED)
    assert not SYNAPSE_REWRITE.match(config["teleop"]["cmdVelTopic"])


@pytest.mark.parametrize("robot_id", ROBOT_IDS)
def test_real_configs_carry_no_timestamp_path_or_host(robot_id):
    text = gen.render(generated(robot_id))
    assert str(REPO) not in text and str(Path.home()) not in text and socket.gethostname() not in text
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)
    assert all(not p.startswith("/") for p in json.loads(text)["skillPaths"])


def test_regeneration_is_byte_identical(tmp_path, capsys):
    root = written_root(tmp_path, capsys)
    first = {p.name: p.read_bytes() for p in config_dir(root).iterdir()}
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop")
    assert code == 0 and out.count("unchanged: ") == 5
    assert {p.name: p.read_bytes() for p in config_dir(root).iterdir()} == first
    assert sorted(first) == sorted([f"{rid}.json" for rid in ROBOT_IDS + ("sim_amr_01",)] + ["camera_01.peer.json"])
    assert all(text.endswith(b"}\n") and b"\r" not in text for text in first.values())
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    assert code == 0 and out.rstrip().endswith("CONFIG CHECK: OK (5 checked, 0 skipped)")


def test_stdout_prints_the_file_text(capsys):
    code, out, _ = run_main(capsys, "--profile", "laptop", "--stdout", "camera_01")
    assert code == 0 and out == gen.render(EXPECTED["camera_01"])


def test_real_configs_on_disk_pass_the_check(capsys):
    code, out, _ = run_main(capsys, "--profile", "laptop", "--check")
    show(capsys, out)
    assert code == 0 and out.rstrip().endswith("CONFIG CHECK: OK (5 checked, 0 skipped)")


def test_real_configs_pass_the_built_core():
    paths = [str(config_dir(REPO) / f"{rid}.json") for rid in ROBOT_IDS]
    results = run_core(CONFIG_CHECK, *paths)
    print(json.dumps(results, indent=1))
    for robot_id, result in zip(ROBOT_IDS, results):
        assert result["ok"], result
        assert result["stripped"] == []
        assert (result["teleop"], result["binding"], result["fallback"]) == ("/hive/cmd_vel_in",) * 3
        assert result["rewritten"] is False
        assert result["capabilities"] == EXPECTED_CAPABILITIES[robot_id]
        assert result["mobileBase"] is True  # A11: what makes Synapse publish a zero Twist on disconnect
        assert result["driveBase"] == (f'Capability "drive_base" is not on robot "{robot_id}"\'s allowlist. '
                                       f'Use ros2_list_capabilities with robot_id="{robot_id}".')


def test_cli_subprocess_check_on_the_real_repo():
    result = subprocess.run([sys.executable, str(GEN_PY), "--check", "--profile", "laptop"], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.rstrip().endswith("CONFIG CHECK: OK (5 checked, 0 skipped)")


# ------------------------------------------------------------ A11: the read-only peer configs

PEER_CAMERA = "/camera/camera/color/image_raw"
PEER_EXPECTED = {
    "robot": {"cameraTopic": PEER_CAMERA, "name": "camera_01", "namespace": ""},
    "robots": [{"cameraTopic": PEER_CAMERA, "capabilities": ["subscribe_once", "take_snapshot"], "default": True,
                "id": "camera_01", "kind": "rover", "name": "camera_01", "namespace": "",
                "profile": {"bindings": {"camera.rgb": PEER_CAMERA, "cmd_vel": "/hive/cmd_vel_in"},
                            "features": ["camera"], "schema": "synapse.profile.v1"},
                "safety": SAFETY}],
    "rosbridge": {"reconnect": True, "reconnectInterval": 3000, "url": "ws://127.0.0.1:9091"},
    "safety": SAFETY,
    "skillPaths": [],
    "teleop": {"cmdVelTopic": "/hive/cmd_vel_in"},
    "transport": {"mode": "rosbridge"},
}


def peer_params(robot_id="camera_01", root=REPO):
    return car_params.resolve(root, robot_id, "laptop", fence=False)


def generated_peer(robot_id="camera_01"):
    return gen.build_peer_config(peer_params(robot_id), ("camera",))


def mutated_peer(change):
    config = copy.deepcopy(generated_peer())
    change(config)
    return config


def _set_profile(c, **items):
    c["robots"][0]["profile"].update(items)


PEER_GATE_BREAKS = [
    pytest.param(lambda c: _set_profile(c, features=["base", "camera"]),
                 "robots[0].profile.features must not hold base", id="mobile_base"),
    pytest.param(lambda c: _set_profile(c, features=["camera", "gripper"]),
                 "robots[0].profile.features must be sensors", id="gripper_feature"),
    pytest.param(lambda c: _set_profile(c, features=[]), "robots[0].profile.features must be sensors",
                 id="no_feature"),
    pytest.param(lambda c: c["robots"][0].pop("profile"), "robots[0].profile is missing", id="no_profile"),
    pytest.param(lambda c: c["robots"][0]["profile"]["bindings"].update(cmd_vel="/cmd_vel"),
                 "$.robots[0].profile.bindings.cmd_vel '/cmd_vel' is the car's command topic", id="binding_is_car"),
    pytest.param(lambda c: c["robots"][0]["profile"]["bindings"].pop("cmd_vel"),
                 "bindings.cmd_vel must be the guard's direct input", id="binding_missing"),
    pytest.param(lambda c: c.pop("teleop"), "teleop.cmdVelTopic is missing or empty", id="teleop_missing"),
    pytest.param(lambda c: c["robots"][0]["capabilities"].append("timed_move"),
                 "robots[0].capabilities must be ['subscribe_once', 'take_snapshot']", id="timed_move"),
    pytest.param(lambda c: c["robots"][0]["capabilities"].remove("take_snapshot"),
                 "robots[0].capabilities must be ['subscribe_once', 'take_snapshot']", id="no_snapshot"),
    pytest.param(lambda c: c["robots"][0].pop("capabilities"), "robots[0].capabilities must be a list",
                 id="allowlist_missing"),
    pytest.param(lambda c: c.update(skillPaths=["agenticros/skills/hive-rc"]), "skillPaths must be empty",
                 id="skill_package"),
    pytest.param(lambda c: c.pop("skillPaths"), "skillPaths must be empty", id="skill_paths_missing"),
    pytest.param(lambda c: c["robots"][0]["safety"].update(workspaceLimits=FENCE),
                 "robots[0].safety.workspaceLimits only on a robot with localization", id="fence"),
    pytest.param(lambda c: c["robots"].append(copy.deepcopy(c["robots"][0])), "robots must hold exactly one robot",
                 id="two_robots"),
    pytest.param(lambda c: c["robots"][0].update(id="lidar_01"), "robots[0].id must be 'camera_01'", id="other_id"),
    pytest.param(lambda c: c["robots"][0].update(namespace="cam"), "robots[0].namespace must be ''",
                 id="namespace"),
]


@pytest.mark.parametrize("change, expect", PEER_GATE_BREAKS)
def test_peer_gate_rejects(change, expect):
    problems = gen.peer_config_problems(mutated_peer(change), peer_params())
    assert any(expect in p for p in problems), problems


def test_the_real_peer_config_passes_both_gates():
    """The generator's gate, then the instance client's own pre-spawn check (hive_agent.act.agenticros)."""
    from hive_agent.act import agenticros
    config = generated_peer()
    assert config == PEER_EXPECTED
    assert gen.peer_config_problems(config, peer_params()) == []
    assert agenticros.peer_config_problem(config, "camera_01") is None
    assert tuple(gen.PEER_CAPABILITIES) == agenticros.PEER_CAPABILITIES
    assert set(gen.PEER_CAPABILITIES) <= set(AGENTICROS_CAPABILITIES) and gen.PEER_SUFFIX == ".peer.json"
    assert agenticros.peer_config_problem(generated("camera_01"), "camera_01") is not None  # its own config is not


def test_build_peer_refuses_a_source_without_the_sensor():
    with pytest.raises(gen.ConfigError, match="lidar_01: a verification source for camera, but it has no camera"):
        gen.build_peer_config(peer_params("lidar_01"), ("camera",))


def _sources(path, sources):
    def change(data):
        rest = {k: v for k, v in data.items() if k != "verification_sources"}
        return rest if sources is None else {**rest, "verification_sources": sources}
    edit_yaml(path, change)


@pytest.mark.parametrize("sources, expect", [
    pytest.param([{"robot": "lidar_01", "sensor": "camera"}],
                 "lidar_01 (peer of gripper_01) not generated: lidar_01: a verification source for camera, "
                 "but it has no camera", id="no_camera"),
    pytest.param([{"robot": "camera_09", "sensor": "camera"}],
                 "camera_09 (peer of gripper_01) not generated: camera_09 is a verification source of gripper_01 "
                 "but no robot of fleet.laptop.yaml", id="not_in_fleet"),
])
def test_write_refuses_a_bad_verification_source(tmp_path, capsys, sources, expect):
    root = copy_root(tmp_path)
    _sources(root / "robots" / "gripper_01.yaml", sources)
    code, out, err = run_main(capsys, "--root", str(root), "--profile", "laptop")
    show(capsys, out + err)
    assert code == 1 and expect in err
    assert not list(config_dir(root).glob("*.peer.json"))
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    assert code == 1 and "FAIL  " + expect.split(" not generated: ")[0] + " cannot be generated" in out


def test_no_peer_config_without_a_verification_source_and_a_left_one_is_stray(tmp_path, capsys):
    root = written_root(tmp_path, capsys)
    assert (config_dir(root) / "camera_01.peer.json").read_text(encoding="utf-8") == gen.render(PEER_EXPECTED)
    _sources(root / "robots" / "gripper_01.yaml", None)
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    show(capsys, out)
    assert code == 1 and "FAIL  stray: agenticros/configs/laptop/camera_01.peer.json" in out


def test_the_peer_config_on_disk_passes_the_built_core():
    """Synapse itself: the peer robot is no mobile base (publishStopForBases skips it, core/src/safety.ts:267-273,
    :321-347) and advertises only the two reads; the car's own config, the bad case, is a base."""
    paths = [str(config_dir(REPO) / "camera_01.peer.json"), str(config_dir(REPO) / "camera_01.json")]
    peer, own = run_core(CONFIG_CHECK, *paths)
    print(json.dumps([peer, own], indent=1))
    assert own["ok"] and own["mobileBase"] is True
    assert peer["ok"] and peer["stripped"] == [] and peer["mobileBase"] is False
    assert (peer["teleop"], peer["binding"], peer["fallback"]) == ("/hive/cmd_vel_in",) * 3
    assert peer["capabilities"] == ["take_snapshot", "subscribe_once"]



def test_check_of_the_selected_robots_leaves_the_others_out(tmp_path, capsys):
    """B4 desktop gate: fleet_up.sh --robot camera_01 refused because lidar_01 and gripper_01 could not be generated
    (arena/arena.desktop.yaml is not on the desktop), though that fleet starts the camera car alone. --check with
    --robot checks those robots' configs only (and no stray files: those are the whole fleet's)."""
    root = written_root(tmp_path, capsys)
    (config_dir(root) / "lidar_01.json").unlink()                              # another robot's problem
    (config_dir(root) / "tank_07.json").write_text("{}\n", encoding="utf-8")   # a stray file
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check", "--robot", "camera_01")
    show(capsys, out)
    assert code == 0 and "lidar_01" not in out and "tank_07" not in out, out
    assert out.rstrip().endswith("CONFIG CHECK: OK (2 checked, 0 skipped)"), out   # its config and its peer config
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check", "--robot", "lidar_01")
    assert code == 1 and "FAIL  missing: agenticros/configs/laptop/lidar_01.json" in out, out
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check", "--robot", "tank_07")
    assert code == 1 and "tank_07" in out, out                                 # a robot the fleet does not have
    code, out, _ = run_main(capsys, "--root", str(root), "--profile", "laptop", "--check")
    assert code == 1 and "lidar_01" in out and "tank_07" in out, out          # the whole fleet: both refused


def test_fleet_up_checks_the_configs_of_the_robots_it_starts():
    text = (REPO / "scripts" / "fleet_up.sh").read_text(encoding="utf-8")
    assert '"$HERE/gen_agenticros_config.py" --check "${CAR_ARGS[@]}"' in text
