"""Tests for hive_agent.body.load_body: overlays per profile, primitive bindings, skill readiness, the digest.

Falsification first: every refusal is shown on a robots/ directory in tmp_path holding one deliberate break; the
accepted loads come after. The real robots/ files are loaded at the end (both profiles).
"""
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml

from body_builders import (
    CAPABILITIES, ROBOT, body, camera, declared, drive, edit_fact, emulated, gripper, inferred, lidar, measured,
    observed, overlay, policy, robots_dir, self_measured, self_overlay, unknown, with_fact, with_in, with_top,
    write_yaml,
)
from hive_agent.body import PRIMITIVES, BodyLoadError, LoadedBody, load_body

REPO = Path(__file__).resolve().parents[2]
HFOV = "camera.hfov_deg"  # unknown in body(), required by its skill look_wide
WHEEL = "drive.wheel_base_m"  # declared in body(), a timed_move binding fact
NAV_PRIMITIVES = ("nav_goal", "path_check", "save_map")  # A6: Nav2 / slam_toolbox on the agent machine


def load(tmp_path, base=None, measured_file=None, emulated_file=None, profile="laptop", self_file=None):
    folder = robots_dir(tmp_path / "robots", body() if base is None else base, measured_file, emulated_file,
                        self_file=self_file)
    return load_body(folder, ROBOT, profile)


def refused(tmp_path, expect, profile="laptop", **files):
    with pytest.raises(BodyLoadError) as info:
        load(tmp_path, profile=profile, **files)
    print(f"REFUSED: {info.value}")
    assert expect in str(info.value), str(info.value)
    return info.value


# ---------------------------------------------------------------- refusals: arguments and files


@pytest.mark.parametrize("profile", ["prod", "", None, "Laptop"])
def test_unknown_profile_refused(tmp_path, profile):
    with pytest.raises(BodyLoadError, match="profile must be one of laptop, desktop"):
        load(tmp_path, profile=profile)


@pytest.mark.parametrize("robot_id", ["../robots/rover_a", "Rover_a", "", "rover_a.emulated", None])
def test_robot_id_that_is_not_an_id_refused(tmp_path, robot_id):
    folder = robots_dir(tmp_path / "robots", body())
    with pytest.raises(BodyLoadError, match="robot id must match"):
        load_body(folder, robot_id, "laptop")


def test_missing_body_file_refused(tmp_path):
    folder = robots_dir(tmp_path / "robots", emulated=overlay("emulated", {"drive.pwm_start": emulated(60)}))
    with pytest.raises(BodyLoadError, match=r"rover_a\.yaml: cannot read"):
        load_body(folder, ROBOT, "laptop")


def test_duplicate_key_refused(tmp_path):
    folder = robots_dir(tmp_path / "robots", body())
    path = folder / f"{ROBOT}.yaml"
    path.write_text(path.read_text(encoding="utf-8") + "schema: hive.body.v1\n", encoding="utf-8")
    with pytest.raises(BodyLoadError, match="duplicate key 'schema'"):
        load_body(folder, ROBOT, "laptop")


def test_empty_overlay_file_refused(tmp_path):
    folder = robots_dir(tmp_path / "robots", body())
    (folder / f"{ROBOT}.measured.yaml").write_text("# nothing yet\n", encoding="utf-8")
    with pytest.raises(BodyLoadError, match="is empty; fill it or delete it"):
        load_body(folder, ROBOT, "desktop")


def test_invalid_body_file_refused_with_its_file_and_fact(tmp_path):
    error = refused(tmp_path, "rover_a.yaml: fact 'drive.pwm_start': value must be null",
                    base=edit_fact(body(), "drive.pwm_start", value=60))
    assert error.problems and error.problems[0][0] == "rover_a.yaml"


def test_base_file_holding_an_overlay_class_refused(tmp_path):
    refused(tmp_path, "evidence 'measured' is not allowed in a body file",
            base=with_fact(body(), "drive.left_gain", measured(0.96)))


@pytest.mark.parametrize("profile", ["laptop", "desktop"])
def test_invalid_measured_overlay_refused_on_every_profile(tmp_path, profile):
    bad = overlay("measured", {"drive.left_gain": {"value": 0.96, "evidence": {"class": "measured"}}})
    refused(tmp_path, "rover_a.measured.yaml: fact 'drive.left_gain': measured facts need source", profile=profile,
            measured_file=bad)


def test_overlay_of_another_robot_refused(tmp_path):
    refused(tmp_path, "robot_id must equal the file name stem 'rover_a'",
            measured_file=overlay("measured", {"drive.left_gain": measured(0.96)}, robot_id="rover_b"))


@pytest.mark.parametrize("kind, fact", [("measured", measured("/scan")), ("emulated", emulated("/scan"))])
def test_overlay_fact_of_a_feature_the_body_lacks_refused(tmp_path, kind, fact):
    files = {f"{kind}_file": overlay(kind, {"lidar.topic": fact})}
    refused(tmp_path, "fact 'lidar.topic': rover_a.yaml has no lidar", **files)


# ---------------------------------------------------------------- refusals: shadowing (laptop)


@pytest.mark.parametrize("key, cls, files", [
    pytest.param(WHEEL, "declared", {}, id="shadows_declared"),
    pytest.param("drive.cmd_qos_depth", "inferred", {}, id="shadows_inferred"),
])
def test_emulated_value_for_a_known_fact_refused(tmp_path, key, cls, files):
    value = {WHEEL: 0.25, "drive.cmd_qos_depth": 5, "drive.left_gain": 1.0, HFOV: 70.0}[key]
    error = refused(tmp_path, f"fact '{key}': the emulated overlay may only fill a fact that is unknown, but it is {cls}",
                    emulated_file=overlay("emulated", {key: emulated(value)}), **files)
    assert error.problems[0][0] == "rover_a.emulated.yaml"


# ---------------------------------------------------------------- B0 refusals: self_measured and policy

FLOOR = "deadband.wheel_start_mps"
CAP_KEY = "speed_caps.wheeled_ground.v_max_mps"
TOP_SPEED = "drive.top_speed_mps"  # unknown in body(); a policy fact in these tests


def write_policy(root, entries):
    """arena/policy.yaml under root (the robots dir's parent) holding {dotted key: value}."""
    nested = {}
    for key, value in entries.items():
        *groups, name = key.split(".")
        node = nested
        for group in groups:
            node = node.setdefault(group, {})
        node[name] = {"value": value, "why": "test policy"}
    (root / "arena").mkdir(parents=True, exist_ok=True)
    return write_yaml(root / "arena" / "policy.yaml", {"schema": "hive.policy.v1", "policy": nested})


def with_policy_fact(value=0.3, key=CAP_KEY):
    return with_fact(body(), TOP_SPEED, policy(value, key=key))


def creeping_body():
    """body() plus a skill that requires the deadband floor (a self-measurable fact)."""
    return with_top(body(), skills={**body()["skills"], "creep": {"requires": ["timed_move", FLOOR]}})


def test_b0_policy_fact_naming_a_missing_key_refused(tmp_path):
    write_policy(tmp_path, {"mission.radius_m": 4.0})
    error = refused(tmp_path, f"fact '{TOP_SPEED}': policy key '{CAP_KEY}' is not in arena/policy.yaml",
                    base=with_policy_fact())
    assert error.problems[0][0] == "rover_a.yaml"


def test_b0_policy_fact_without_a_policy_file_refused(tmp_path):
    refused(tmp_path, "arena/policy.yaml", base=with_policy_fact())


def test_b0_policy_fact_with_another_value_than_the_policy_refused(tmp_path):
    write_policy(tmp_path, {CAP_KEY: 0.25})
    refused(tmp_path, f"fact '{TOP_SPEED}': value 0.3 but arena/policy.yaml {CAP_KEY} is 0.25",
            base=with_policy_fact())


def test_b0_invalid_policy_file_refused(tmp_path):
    (tmp_path / "arena").mkdir()
    (tmp_path / "arena" / "policy.yaml").write_text("schema: hive.policy.v1\npolicy: {mission: {radius_m: 4}}\n",
                                                    encoding="utf-8")
    refused(tmp_path, "policy.mission.radius_m must be an entry {value, why}", base=with_policy_fact())


@pytest.mark.parametrize("profile", ["laptop", "desktop"])
def test_b0_invalid_self_overlay_refused_on_every_profile(tmp_path, profile):
    files = {"self_file": self_overlay({"camera.topic": self_measured("/front/image")}, profile=profile)}
    error = refused(tmp_path, "fact 'camera.topic': not a physical response value", profile=profile, **files)
    assert error.problems[0][0] == "rover_a.self.yaml"


def test_b0_self_overlay_fact_of_a_feature_the_body_lacks_refused(tmp_path):
    refused(tmp_path, "fact 'lidar.mount_x_m': rover_a.yaml has no lidar",
            self_file=self_overlay({"lidar.mount_x_m": self_measured(0.05)}))


def test_b0_desktop_still_refuses_emulated_and_a_laptop_self_overlay_does_not_lift_it(tmp_path):
    files = {"emulated_file": overlay("emulated", {FLOOR: emulated(0.15)}),
             "self_file": self_overlay({FLOOR: self_measured(0.12)}, profile="laptop")}
    refused(tmp_path, f"would need an emulated value: {FLOOR}", profile="desktop", base=creeping_body(), **files)


# ---------------------------------------------------------------- B0 loads (after the refusals)


def test_b0_a_self_overlay_changes_the_body_digest(tmp_path):
    plain = load(tmp_path / "plain")
    calibrated = load(tmp_path / "self", self_file=self_overlay({FLOOR: self_measured(0.12)}))
    assert plain.digest != calibrated.digest
    assert calibrated.facts[FLOOR].value == 0.12 and calibrated.facts[FLOOR].evidence_class == "self_measured"
    assert calibrated.facts[FLOOR].evidence.by == ROBOT and calibrated.facts[FLOOR].evidence.data.startswith("runs/calib/")
    assert load(tmp_path / "self").digest == calibrated.digest  # the same files, the same digest


@pytest.mark.parametrize("profile", ["laptop", "desktop"])
def test_b0_self_measured_beats_declared_measured_and_emulated(tmp_path, profile):
    base = with_fact(body(), "drive.left_gain", declared(1.0, contains="gain"))
    files = {"measured_file": overlay("measured", {"drive.right_gain": measured(0.96)}),
             "emulated_file": overlay("emulated", {FLOOR: emulated(0.15)}),
             "self_file": self_overlay({"drive.left_gain": self_measured(0.97), "drive.right_gain": self_measured(0.98),
                                        FLOOR: self_measured(0.12)}, profile=profile)}
    lb = load(tmp_path, base=base, profile=profile, **files)
    for key, value in (("drive.left_gain", 0.97), ("drive.right_gain", 0.98), (FLOOR, 0.12)):
        assert (lb.facts[key].value, lb.facts[key].evidence_class) == (value, "self_measured"), key
    assert lb.summary()["evidence"]["self_measured"] == 3


def test_b0_a_self_overlay_of_the_other_profile_is_not_applied(tmp_path):
    base = with_fact(body(), "drive.left_gain", declared(1.0, contains="gain"))
    for profile, other in (("laptop", "desktop"), ("desktop", "laptop")):
        lb = load(tmp_path / profile, base=base, profile=profile,
                  self_file=self_overlay({"drive.left_gain": self_measured(0.97)}, profile=other))
        assert (lb.facts["drive.left_gain"].value, lb.facts["drive.left_gain"].evidence_class) == (1.0, "declared")
        assert lb.digest == load(tmp_path / f"{profile}_plain", base=base, profile=profile).digest


def test_b0_desktop_loads_once_its_own_self_overlay_fills_the_fact(tmp_path):
    files = {"emulated_file": overlay("emulated", {FLOOR: emulated(0.15)}),
             "self_file": self_overlay({FLOOR: self_measured(0.12)}, profile="desktop")}
    lb = load(tmp_path, base=creeping_body(), profile="desktop", **files)
    assert lb.unknown_requirements("creep") == () and lb.facts[FLOOR].evidence_class == "self_measured"


def test_b0_the_loader_checks_the_format_of_data_not_its_file(tmp_path):
    """The raw data under runs/calib/ is machine-local: scripts/body_lint.py checks it exists, the loader does not."""
    lb = load(tmp_path, self_file=self_overlay({FLOOR: self_measured(0.12, data="runs/calib/gone/run.jsonl")}))
    assert not (tmp_path / "runs").exists() and lb.facts[FLOOR].value == 0.12


def test_b0_a_policy_fact_loads_labelled_with_its_key(tmp_path):
    write_policy(tmp_path, {CAP_KEY: 0.3, "mission.radius_m": 4})
    lb = load(tmp_path, base=with_policy_fact())
    assert (lb.facts[TOP_SPEED].value, lb.facts[TOP_SPEED].evidence_class) == (0.3, "policy")
    assert lb.facts[TOP_SPEED].evidence.key == CAP_KEY and lb.summary()["evidence"]["policy"] == 1
    write_policy(tmp_path / "int", {"mission.radius_m": 4.0})  # an int fact equals a float policy of its value
    lb = load(tmp_path / "int", base=with_fact(body(), "drive.pwm_max", policy(4, key="mission.radius_m")))
    assert lb.facts["drive.pwm_max"].evidence_class == "policy"


def test_b0_a_body_without_policy_facts_needs_no_policy_file(tmp_path):
    assert not (tmp_path / "arena").exists() and load(tmp_path).summary()["evidence"]["policy"] == 0


# ---------------------------------------------------------------- refusals: (a) primitives without a binding

NO_CAMERA = {"sensors": [], "skills": {}}

BINDING_REFUSED = [
    pytest.param(with_top(body(), **NO_CAMERA), "primitive 'snapshot' has no binding: it needs a camera sensor",
                 id="snapshot_without_camera"),
    pytest.param(with_in(body(), "agenticros", capabilities=["list_topics", "subscribe_once", "timed_move"]),
                 "primitive 'snapshot' has no binding: it needs take_snapshot in agenticros.capabilities",
                 id="snapshot_without_capability"),
    pytest.param(with_top(body(), sensors=[camera(type=declared("sensor_msgs/msg/Image", contains="Image"))]),
                 "primitive 'snapshot' has no binding: it needs camera.topic known (it is unknown)",
                 id="snapshot_with_unknown_topic"),
    pytest.param(with_fact(body(), WHEEL, unknown()),
                 "primitive 'timed_move' has no binding: it needs drive.wheel_base_m known (it is unknown)",
                 id="timed_move_with_unknown_wheel_base"),
    pytest.param(with_in(body(), "agenticros", capabilities=["subscribe_once", "take_snapshot"]),
                 "primitive 'timed_move' has no binding: it needs timed_move in agenticros.capabilities",
                 id="timed_move_without_capability"),
    pytest.param(with_fact(body(), "drive.cmd_type", unknown()),
                 "primitive 'stop' has no binding: it needs drive.cmd_type known (it is unknown)",
                 id="stop_with_unknown_cmd_type"),
    pytest.param(with_top(body(), morphology="fixed_manipulator", actuators=[], primitives=["read", "stop", "wait"],
                          skills={}), "primitive 'stop' has no binding: it needs a drive actuator",
                 id="stop_without_drive"),
    pytest.param(with_top(body(), primitives=["read", "gripper_set", "wait"], skills={}),
                 "primitive 'gripper_set' has no binding: it needs a gripper actuator", id="gripper_set_without_gripper"),
    pytest.param(with_top(body(), primitives=["gripper_set"], skills={}, actuators=[drive(), gripper(
        topic=declared("/gripper_open", contains="gripper"))]),
                 "primitive 'gripper_set' has no binding: it needs gripper.type known", id="gripper_set_unknown_type"),
    pytest.param(with_in(body(), "agenticros", capabilities=["take_snapshot", "timed_move"]),
                 "primitive 'read' has no binding: it needs subscribe_once in agenticros.capabilities",
                 id="read_without_subscribe_once"),
    pytest.param(with_top(body(), primitives=["check_fresh"], skills={},
                          agenticros={"kind": "rover", "capabilities": ["list_topics"]}),
                 "primitive 'check_fresh' has no binding: it needs subscribe_once", id="check_fresh_without_capability"),
] + [pytest.param(with_top(body(), primitives=["read", name], skills={}),
                  f"primitive '{name}' has no binding: it needs {name} in agenticros.capabilities",
                  id=f"{name}_without_capability") for name in NAV_PRIMITIVES
] + [pytest.param(with_top(body(), primitives=["read", name], skills={},
                           agenticros={"kind": "rover", "capabilities": CAPABILITIES + [name]}),
                  f"primitive '{name}' has no binding: it needs localization.method "
                  f"{'slam' if name == 'save_map' else 'slam or tracked'}",
                  id=f"{name}_without_slam") for name in NAV_PRIMITIVES
] + [pytest.param(with_top(body(), primitives=["read", name], skills={}, localization={"method": "slam"},
                           agenticros={"kind": "rover", "capabilities": CAPABILITIES + [name]}),
                  f"primitive '{name}' has no binding: it needs a lidar sensor",
                  id=f"{name}_without_lidar") for name in NAV_PRIMITIVES
] + [  # A10: a tracked body has no map of its own to save, and its nav_goal still needs a known drive
    pytest.param(with_top(body(), primitives=["read", "save_map"], skills={}, sensors=[lidar()],
                          localization={"method": "tracked", "observer": "lidar_x"},
                          agenticros={"kind": "rover", "capabilities": CAPABILITIES + ["save_map"]}),
                 "primitive 'save_map' has no binding: it needs localization.method slam", id="save_map_tracked"),
    pytest.param(with_fact(with_top(body(), primitives=["read", "nav_goal"], skills={},
                                    localization={"method": "tracked", "observer": "lidar_x"},
                                    agenticros={"kind": "rover", "capabilities": CAPABILITIES + ["nav_goal"]}),
                           "drive.cmd_type", unknown()),
                 "primitive 'nav_goal' has no binding: it needs drive.cmd_type known", id="nav_goal_tracked_unknown"),
]


@pytest.mark.parametrize("base, expect", BINDING_REFUSED)
def test_primitive_without_a_binding_refused(tmp_path, base, expect):
    for profile in ("laptop", "desktop"):
        error = refused(tmp_path / profile, expect, profile=profile, base=base)
        assert error.problems[-1][0] == "rover_a (resolved)"


def test_every_problem_of_a_body_is_reported_at_once(tmp_path):
    base = with_in(with_fact(body(), WHEEL, unknown()), "agenticros", capabilities=["list_topics"])
    error = refused(tmp_path, "primitive 'read'", base=base)
    names = {p.split("'")[1] for _, p in error.problems}
    assert {"read", "check_fresh", "snapshot", "timed_move"} <= names
    assert f"({len(error.problems)} problems)" in str(error)


def test_insane_overlaid_facts_refused(tmp_path):
    files = {"emulated_file": overlay("emulated", {"drive.pwm_start": emulated(60), "drive.pwm_dead": emulated(70)})}
    error = refused(tmp_path, "drive.pwm_dead (70) must be <= drive.pwm_start (60)", **files)
    assert error.problems[0][0] == "rover_a (resolved)"
    refused(tmp_path / "neg", "fact 'deadband.wheel_start_mps': value must be > 0, got -0.15",
            emulated_file=overlay("emulated", {"deadband.wheel_start_mps": emulated(-0.15)}))


# ---------------------------------------------------------------- refusals: (h) the desktop never takes an emulated value


def test_desktop_refuses_a_body_that_would_need_an_emulated_value(tmp_path):
    files = {"emulated_file": overlay("emulated", {HFOV: emulated(69.0)})}
    error = refused(tmp_path, f"would need an emulated value: {HFOV}", profile="desktop", **files)
    assert error.problems[0][0] == "rover_a (desktop)"
    assert "look_wide" in str(error)


def test_desktop_refuses_an_emulated_binding_fact(tmp_path):
    """A primitive's binding fact counts as required too: the emulated value would make timed_move bound."""
    base = with_fact(body(), WHEEL, unknown())
    files = {"emulated_file": overlay("emulated", {WHEEL: emulated(0.2032)})}
    assert load(tmp_path / "laptop", base=base, **files).facts[WHEEL].evidence_class == "emulated"
    error = refused(tmp_path / "desktop", f"would need an emulated value: {WHEEL}", profile="desktop", base=base,
                    **files)
    assert "timed_move" in str(error)


def test_desktop_refuses_an_emulated_overlay_it_cannot_judge(tmp_path):
    folder = robots_dir(tmp_path / "robots", body())
    (folder / f"{ROBOT}.emulated.yaml").write_text("facts: [not, valid\n", encoding="utf-8")
    with pytest.raises(BodyLoadError, match="rover_a.emulated.yaml: invalid YAML"):
        load_body(folder, ROBOT, "desktop")


# ---------------------------------------------------------------- loads (after the refusals)


def test_desktop_loads_the_same_body_once_a_measured_overlay_fills_the_fact(tmp_path):
    files = {"emulated_file": overlay("emulated", {HFOV: emulated(69.0)}),
             "measured_file": overlay("measured", {HFOV: measured(68.5)})}
    lb = load(tmp_path, profile="desktop", **files)
    assert lb.facts[HFOV].value == 68.5 and lb.facts[HFOV].evidence_class == "measured"
    assert lb.unknown_requirements("look_wide") == ()


def test_desktop_never_holds_an_emulated_value(tmp_path):
    files = {"emulated_file": overlay("emulated", {"drive.pwm_start": emulated(60),
                                                   "places.parked_at": emulated("dock")})}
    lb = load(tmp_path, profile="desktop", **files)
    assert lb.facts["drive.pwm_start"].value is None and lb.parked_at is None
    assert all(fact.evidence_class != "emulated" for fact in lb.facts.values())
    assert "emulated" not in lb.normalized_yaml and lb.summary()["evidence"]["emulated"] == 0
    laptop = load(tmp_path / "laptop", profile="laptop", **files)
    assert laptop.facts["drive.pwm_start"].value == 60 and laptop.parked_at == "dock"


def test_desktop_does_not_open_the_emulated_overlay_when_nothing_required_is_unknown(tmp_path):
    base = with_top(body(), skills={"capture_image": {"requires": ["snapshot", "camera.topic", "camera.type"]}})
    folder = robots_dir(tmp_path / "robots", base)
    (folder / f"{ROBOT}.emulated.yaml").write_text("facts: [not, valid\n", encoding="utf-8")
    assert load_body(folder, ROBOT, "desktop").unknown_requirements("capture_image") == ()
    with pytest.raises(BodyLoadError, match="rover_a.emulated.yaml"):
        load_body(folder, ROBOT, "laptop")


def test_desktop_without_an_emulated_value_loads_and_the_skill_is_not_ready(tmp_path):
    lb = load(tmp_path, profile="desktop", emulated_file=overlay("emulated", {"drive.pwm_start": emulated(60)}))
    assert lb.unknown_requirements("look_wide") == (HFOV,)


def test_unknown_requirements_name_the_required_unknown_facts(tmp_path):
    """(b): the instance maps a non-empty answer to not_ready."""
    lb = load(tmp_path)
    assert lb.unknown_requirements("look_wide") == (HFOV,)
    assert lb.unknown_requirements("capture_image") == ()
    with pytest.raises(KeyError):
        lb.unknown_requirements("fly")
    assert lb.summary()["skills"]["look_wide"] == {"requires": ["snapshot", HFOV], "unknown": [HFOV]}


def test_an_emulated_value_makes_the_skill_ready_on_the_laptop(tmp_path):
    lb = load(tmp_path, emulated_file=overlay("emulated", {HFOV: emulated(69.0)}))
    assert lb.unknown_requirements("look_wide") == ()
    assert lb.facts[HFOV].evidence_class == "emulated"


def test_bindings_are_judged_on_the_overlaid_body(tmp_path):
    base = with_fact(body(), WHEEL, unknown())
    lb = load(tmp_path, base=base, measured_file=overlay("measured", {WHEEL: measured(0.205)}), profile="desktop")
    assert "timed_move" in lb.primitives and lb.facts[WHEEL].value == 0.205


def test_overlay_order_measured_wins_on_the_desktop_emulated_fills_only_unknown_on_the_laptop(tmp_path):
    files = {"measured_file": overlay("measured", {WHEEL: measured(0.205), "drive.left_gain": measured(0.96)}),
             "emulated_file": overlay("emulated", {"drive.pwm_start": emulated(60), "drive.right_gain": emulated(0.98)})}
    desktop = load(tmp_path / "desktop", profile="desktop", **files)
    assert (desktop.facts[WHEEL].value, desktop.facts[WHEEL].evidence_class) == (0.205, "measured")
    assert desktop.facts[WHEEL].evidence.source == "runs/commissioning/test.json"
    assert desktop.facts["drive.left_gain"].value == 0.96
    assert desktop.facts["drive.cmd_qos_depth"].evidence_class == "inferred"
    assert (desktop.facts["drive.pwm_start"].value, desktop.facts["drive.pwm_start"].evidence_class) == (None, "unknown")
    assert desktop.model.actuators[0].wheel_base_m.value == 0.205  # the model is the overlaid one
    # B1: the measured overlay is the real car's; the laptop's car is the emulator (body + emulated only)
    laptop = load(tmp_path / "laptop", profile="laptop", **files)
    assert (laptop.facts[WHEEL].value, laptop.facts[WHEEL].evidence_class) != (0.205, "measured")
    assert laptop.facts["drive.left_gain"].evidence_class == "unknown"
    assert (laptop.facts["drive.pwm_start"].value, laptop.facts["drive.pwm_start"].evidence_class) == (60, "emulated")
    assert laptop.model.actuators[0].wheel_base_m.value != 0.205


@pytest.mark.parametrize("key, cls, value, files", [
    pytest.param("drive.left_gain", "measured", 1.0,
                 {"measured_file": overlay("measured", {"drive.left_gain": measured(0.96)})}, id="beside_measured"),
    pytest.param(HFOV, "observed", 70.0, {"measured_file": overlay("measured", {HFOV: observed(69.0)})},
                 id="beside_observed"),
])
def test_emulated_value_beside_a_measured_one_is_the_laptops(tmp_path, key, cls, value, files):
    """B1: an emulated value for a fact the measured overlay knows is not a shadow: the two never meet (the measured
    overlay applies on the desktop, the emulated one on the laptop)."""
    emulated_file = overlay("emulated", {key: emulated(value)})
    laptop = load(tmp_path / "laptop", profile="laptop", emulated_file=emulated_file, **files)
    assert (laptop.facts[key].value, laptop.facts[key].evidence_class) == (value, "emulated")
    desktop = load(tmp_path / "desktop", profile="desktop", emulated_file=emulated_file, **files)
    assert desktop.facts[key].evidence_class == cls


def test_an_observed_value_wins_like_a_measured_one(tmp_path):
    lb = load(tmp_path, measured_file=overlay("measured", {"camera.topic": observed("/front/image")}),
              profile="desktop")
    assert lb.facts["camera.topic"].value == "/front/image" and lb.facts["camera.topic"].evidence_class == "observed"


def test_loaded_body_api(tmp_path):
    lb = load(tmp_path, emulated_file=overlay("emulated", {"places.parked_at": emulated("dock")}))
    assert isinstance(lb, LoadedBody)
    assert (lb.robot_id, lb.profile, lb.kind, lb.parked_at) == (ROBOT, "laptop", "rover", "dock")
    assert dict(lb.safety) == {"v_max_mps": 0.3, "w_max_radps": 2.0}
    assert lb.primitives == ("read", "check_fresh", "snapshot", "timed_move", "stop", "wait")
    assert dict(lb.skills) == {"capture_image": ("snapshot", "camera.topic", "camera.type"),
                               "look_wide": ("snapshot", HFOV)}
    assert set(lb.primitives) <= set(PRIMITIVES)
    assert list(lb.facts)[:2] == ["drive.cmd_topic", "drive.cmd_type"] and "frames.base" in lb.facts
    with pytest.raises(TypeError):
        lb.facts["drive.cmd_topic"] = None
    with pytest.raises(TypeError):
        lb.skills["x"] = ()
    with pytest.raises(Exception):
        lb.digest = "0" * 64  # noqa


def test_summary_is_json_safe_and_complete(tmp_path):
    lb = load(tmp_path, emulated_file=overlay("emulated", {"drive.pwm_start": emulated(60)}))
    summary = json.loads(json.dumps(lb.summary(), allow_nan=False))
    assert summary == {
        "robot_id": ROBOT, "profile": "laptop", "digest": lb.digest, "morphology": "wheeled_ground",
        "sensors": [{"id": "camera", "kind": "camera"}], "actuators": [{"id": "drive", "kind": "differential_drive"}],
        "primitives": list(lb.primitives),
        "skills": {"capture_image": {"requires": ["snapshot", "camera.topic", "camera.type"], "unknown": []},
                   "look_wide": {"requires": ["snapshot", HFOV], "unknown": [HFOV]}},
        "evidence": {"declared": 5, "observed": 0, "measured": 0, "inferred": 3, "emulated": 1,
                     "unknown": len(lb.facts) - 9, "self_measured": 0, "policy": 0},
        "parked_at": None, "safety": {"v_max_mps": 0.3, "w_max_radps": 2.0},
    }


# ---------------------------------------------------------------- the digest


def test_digest_is_the_sha256_of_the_normalized_yaml(tmp_path):
    lb = load(tmp_path)
    assert lb.digest == hashlib.sha256(lb.normalized_yaml.encode("utf-8")).hexdigest()
    assert len(lb.digest) == 64 and set(lb.digest) <= set("0123456789abcdef")
    assert yaml.safe_load(lb.normalized_yaml) == lb.model.model_dump(by_alias=True, mode="json")


def test_digest_is_stable_for_the_same_input(tmp_path):
    first = load(tmp_path / "a")
    second = load(tmp_path / "b")
    assert first.digest == second.digest == load(tmp_path / "a").digest
    folder = tmp_path / "a" / "robots"
    path = folder / f"{ROBOT}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    path.write_text("# a comment changes nothing\n" + yaml.safe_dump(dict(reversed(list(data.items())))),
                    encoding="utf-8")
    assert load_body(folder, ROBOT, "laptop").digest == first.digest


@pytest.mark.parametrize("change", [
    pytest.param(lambda d: with_fact(d, WHEEL, declared(0.2033, contains="wheel_base = 0.2032")), id="one_value"),
    pytest.param(lambda d: edit_fact(d, WHEEL, contains="wheel_base"), id="one_citation"),
    pytest.param(lambda d: with_in(d, "safety", v_max_mps=0.25), id="one_cap"),
    pytest.param(lambda d: with_top(d, primitives=["read", "check_fresh", "snapshot", "timed_move", "stop"]),
                 id="one_primitive_less"),
])
def test_one_changed_value_changes_the_digest(tmp_path, change):
    assert load(tmp_path / "a").digest != load(tmp_path / "b", base=change(body())).digest


def test_profiles_give_different_digests_when_an_emulated_value_applies(tmp_path):
    files = {"emulated_file": overlay("emulated", {"drive.pwm_start": emulated(60)})}
    assert load(tmp_path, profile="laptop", **files).digest != load(tmp_path, profile="desktop", **files).digest
    assert load(tmp_path / "plain", profile="laptop").digest == load(tmp_path / "plain", profile="desktop").digest


# ---------------------------------------------------------------- other bodies


def test_a_lidar_and_gripper_body_loads(tmp_path):
    base = with_top(
        body(), sensors=[lidar(topic=declared("/scan", contains="scan"), type=declared("sensor_msgs/msg/LaserScan",
                                                                                      contains="LaserScan"))],
        actuators=[drive(cmd_topic=declared("/cmd_vel", contains="cmd_vel"),
                         cmd_type=declared("geometry_msgs/msg/Twist", contains="Twist"), wheel_base_m=inferred(0.2)),
                   gripper(topic=declared("/gripper_open", contains="gripper"),
                           type=declared("std_msgs/msg/Bool", contains="Bool"), open_value=declared(True, contains="x"))],
        primitives=["read", "check_fresh", "timed_move", "stop", "gripper_set", "wait"],
        skills={"pick": {"requires": ["gripper_set", "timed_move", "gripper.open_value", "lidar.topic"]}})
    lb = load(tmp_path, base=base)
    assert lb.unknown_requirements("pick") == ()
    assert [a["id"] for a in lb.summary()["actuators"]] == ["drive", "gripper"]
    assert not any(key.startswith("camera.") for key in lb.facts)


def test_a_slam_lidar_rover_with_the_nav_primitives_loads(tmp_path):
    base = with_top(
        body(), sensors=[lidar(topic=declared("/scan", contains="scan"), type=declared("sensor_msgs/msg/LaserScan",
                                                                                      contains="LaserScan"))],
        primitives=["read", "check_fresh", "timed_move", "stop", "wait", *NAV_PRIMITIVES],
        skills={"go": {"requires": ["nav_goal", "path_check", "lidar.mount_x_m"]}},
        localization={"method": "slam", "note": "slam_toolbox on the agent machine"},
        agenticros={"kind": "rover", "capabilities": CAPABILITIES + list(NAV_PRIMITIVES)})
    lb = load(tmp_path, base=base)
    assert set(NAV_PRIMITIVES) <= set(lb.primitives)
    assert lb.unknown_requirements("go") == ("lidar.mount_x_m",)
    lb = load(tmp_path / "filled", base=with_fact(base, "lidar.mount_x_m", inferred(0.0)))
    assert lb.unknown_requirements("go") == ()


def test_a_tracked_rover_without_a_lidar_has_nav_goal_and_path_check(tmp_path):
    """A10: the observer's lidar localizes it; nav_goal and path_check bind without a sensor of its own."""
    base = with_top(
        body(), sensors=[], primitives=["read", "check_fresh", "timed_move", "stop", "wait", "nav_goal", "path_check"],
        skills={"go": {"requires": ["nav_goal", "path_check"]}},
        localization={"method": "tracked", "observer": "lidar_x"},
        agenticros={"kind": "rover", "capabilities": CAPABILITIES + ["nav_goal", "path_check"]})
    lb = load(tmp_path, base=base)
    assert lb.localization == "tracked" and lb.observer == "lidar_x"
    assert [s[0] for s in lb.pose_sensors()] == ["robot_pose", "localization", "track_state"]
    assert lb.unknown_requirements("go") == ()
    assert load(tmp_path / "slam", base=with_top(body())).observer is None


def test_bodies_written_by_hand_as_yaml_text_load(tmp_path):
    """Flow style, anchors and quoted commits, as the real files are written."""
    folder = tmp_path / "robots"
    folder.mkdir()
    data = body()
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None)
    (folder / f"{ROBOT}.yaml").write_text(text, encoding="utf-8")
    assert load_body(folder, ROBOT, "laptop").robot_id == ROBOT


# ---------------------------------------------------------------- the real robots/ files

REAL = {"camera_01": ("camera_post", ("capture_image", "inspect_area", "search_object", "approach_object")),  # A13
        "lidar_01": ("lidar_post", ("scan_route", "navigate_to", "map_area")),  # A6: navigate_to, A7: map_area
        "gripper_01": ("dropoff_zone", ("pick_object", "place_object", "navigate_to"))}  # A10: navigate_to (tracked)


@pytest.mark.parametrize("robot_id", sorted(REAL))
def test_real_bodies_load_on_both_profiles(robot_id):
    parked, skills = REAL[robot_id]
    laptop = load_body(REPO / "robots", robot_id, "laptop")
    desktop = load_body(REPO / "robots", robot_id, "desktop")
    assert laptop.parked_at == parked and desktop.parked_at is None
    assert tuple(laptop.skills) == skills
    assert all(laptop.unknown_requirements(s) == () == desktop.unknown_requirements(s) for s in skills)
    assert laptop.kind == desktop.kind == "rover"
    assert dict(laptop.safety) == {"v_max_mps": 0.3, "w_max_radps": 2.5}
    assert laptop.digest != desktop.digest
    assert all(f.evidence_class in ("declared", "inferred", "unknown") for f in laptop.facts.values()
               if f.evidence_class != "emulated")
    # B1: the real car's observed facts, desktop only
    assert {f.evidence_class for f in desktop.facts.values()} == {"declared", "inferred", "unknown", "observed"}


def test_real_bodies_copied_give_the_same_digest(tmp_path):
    shutil.copytree(REPO / "robots", tmp_path / "robots")
    for robot_id in REAL:
        assert (load_body(tmp_path / "robots", robot_id, "laptop").digest
                == load_body(REPO / "robots", robot_id, "laptop").digest)
    write_yaml(tmp_path / "unused.yaml", {"a": 1})  # a stray file elsewhere changes nothing
    assert set(CAPABILITIES) == {"gripper_set", "list_topics", "subscribe_once", "take_snapshot", "timed_move"}


def test_a_loaded_body_names_its_verification_sources(tmp_path):
    """A11: (robot, sensor) pairs a peer session reads for this body; none when the body names none."""
    assert load(tmp_path / "none").verification_sources == ()
    lb = load(tmp_path / "one", base=with_top(body(), verification_sources=[{"robot": "camera_x", "sensor": "camera"}]))
    assert lb.verification_sources == (("camera_x", "camera"),)
