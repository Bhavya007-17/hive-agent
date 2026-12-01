"""hive.step-plan.v1 and its validator, against the real laptop bodies. The validator is shown rejecting each bad
plan (unknown primitive, a primitive the body lacks, an over-limit arg, a sensor read before check_fresh, a commit
point that names no step, another body) before it approves the skills' own templates."""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hive_agent.body import load_body
from hive_agent.skills import step_plan as sp

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def lidar():
    return load_body(REPO / "robots", "lidar_01", "laptop")


@pytest.fixture(scope="module")
def camera():
    return load_body(REPO / "robots", "camera_01", "laptop")


def plan(body, steps, commit="report", **kw):
    data = {"schema": sp.SCHEMA, "attempt_id": "1.t1.a1-abcd", "robot_id": body.robot_id, "skill": "scan_route",
            "body_digest": body.digest, "steps": steps, "commit_point": commit, "planner": "template",
            "rationale": "test"}
    data.update(kw)
    return sp.StepPlan.model_validate(data)


def scan_steps(read_first=False):
    fresh = {"id": "fresh", "primitive": "check_fresh", "args": {"sensor": "lidar", "timeout_ms": 500}}
    reads = [{"id": f"r{i}", "primitive": "read", "args": {"sensor": "lidar", "timeout_ms": 500}} for i in range(1, 6)]
    tail = [{"id": "classify", "primitive": "classify", "args": {"route_id": "pickup_corridor"}},
            {"id": "report", "primitive": "report", "args": {}}]
    return (reads + [fresh] if read_first else [fresh] + reads) + tail


def test_good_scan_plan_passes(lidar):
    assert sp.plan_problems(plan(lidar, scan_steps()), lidar) == []


@pytest.mark.parametrize("change, expect", [
    (lambda s: s + [{"id": "fly", "primitive": "fly_to", "args": {}}], "unknown primitive fly_to"),
    (lambda s: s + [{"id": "grip", "primitive": "gripper_set", "args": {"open": True}}], "not in the body"),
    (lambda s: s + [{"id": "move", "primitive": "timed_move", "args": {"v": 0.5, "w": 0.0, "duration_s": 1.0}}],
     "v 0.5 exceeds"),
    (lambda s: s + [{"id": "move", "primitive": "timed_move", "args": {"v": 0.1, "w": 3, "duration_s": 1.0}}],
     "w 3 exceeds"),
    (lambda s: s + [{"id": "move", "primitive": "timed_move", "args": {"v": 0.1, "w": 0.0, "duration_s": 9}}],
     "duration_s"),
    (lambda s: s + [{"id": "wait", "primitive": "wait", "args": {"seconds": -1}}], "seconds"),
    (lambda s: [dict(s[0], args={"sensor": "lidar", "timeout_ms": 10 ** 9})] + s[1:], "timeout_ms"),
    (lambda s: [dict(s[0], args={"sensor": "sonar", "timeout_ms": 500})] + s[1:], "sensor sonar"),
    (lambda s: [dict(s[0], args={"sensor": "lidar"})] + s[1:], "timeout_ms"),
    (lambda s: [dict(s[0], args={"sensor": "lidar", "timeout_ms": 500, "extra": 1})] + s[1:], "unknown arg extra"),
])
def test_bad_steps_are_rejected(lidar, change, expect):
    problems = sp.plan_problems(plan(lidar, change(scan_steps())), lidar)
    print("REJECTED:", problems)
    assert any(expect in p for p in problems), problems


def test_a_sensor_read_before_check_fresh_is_rejected(lidar):
    problems = sp.plan_problems(plan(lidar, scan_steps(read_first=True)), lidar)
    assert any("before a check_fresh of lidar" in p for p in problems), problems


def test_commit_point_must_name_a_step(lidar):
    problems = sp.plan_problems(plan(lidar, scan_steps(), commit="publish"), lidar)
    assert any("commit_point publish" in p for p in problems), problems


def test_plan_of_another_body_is_rejected(lidar, camera):
    problems = sp.plan_problems(plan(lidar, scan_steps()), camera)
    assert any("robot" in p for p in problems) and any("body_digest" in p for p in problems), problems


@pytest.mark.parametrize("bad", [
    dict(planner="oracle"), dict(steps=[]), dict(schema="hive.step-plan.v0"),
    dict(steps=[{"id": "a", "primitive": "report", "args": {}}, {"id": "a", "primitive": "report", "args": {}}]),
    dict(steps=[{"id": "Bad Id", "primitive": "report", "args": {}}]),
])
def test_bad_shapes_are_refused(lidar, bad):
    steps = bad.pop("steps", scan_steps())
    with pytest.raises(ValidationError):
        plan(lidar, steps, **bad)


def test_camera_template_shape_passes(camera):
    steps = [{"id": "fresh", "primitive": "check_fresh", "args": {"sensor": "camera", "timeout_ms": 1000}},
             {"id": "snap", "primitive": "snapshot", "args": {"sensor": "camera", "timeout_ms": 5000}},
             {"id": "store", "primitive": "store_image", "args": {}},
             {"id": "detect", "primitive": "detect", "args": {"area_id": "work_area", "label": "red_block"}},
             {"id": "report", "primitive": "report", "args": {}}]
    p = plan(camera, steps, skill="inspect_area")
    assert sp.plan_problems(p, camera) == []
    assert sp.plan_problems(plan(camera, steps[1:], skill="inspect_area"), camera)  # snapshot without check_fresh


def test_plan_json_round_trip(lidar):
    """The wire form (as_json, by alias, json.dumps'd onto /<robot_id>/agent/plan, read back by a4_checks.py)."""
    p = plan(lidar, scan_steps())
    wire = json.dumps(p.as_json(), sort_keys=True)
    assert "schema_" not in json.loads(wire) and json.loads(wire)["schema"] == sp.SCHEMA
    assert sp.StepPlan.model_validate_json(wire) == p
    assert sp.StepPlan.model_validate_json(p.model_dump_json(by_alias=True)) == p


def test_the_field_name_schema_is_not_a_plan_key(lidar):
    """extra="forbid" without validate_by_name: "schema_" is an extra key. pydantic-core 2.50 (pydantic 2.14) refuses
    it in JSON as well; 2.46 (pydantic 2.13) dropped it there unseen and filled the default, so only the Python path
    is the same on both."""
    data = plan(lidar, scan_steps()).as_json()
    data["schema_"] = data.pop("schema")
    with pytest.raises(ValidationError, match="schema_"):
        sp.StepPlan.model_validate(data)


@pytest.mark.parametrize("args, expect", [
    ({}, "missing arg name"),
    ({"name": "map_1", "path": "/tmp"}, "unknown arg path"),
    ({"name": "../../etc/map"}, "name '../../etc/map' must match"),
    ({"name": "/abs/map"}, "must match"),
    ({"name": 3}, "name 3 must match"),
])
def test_save_map_takes_one_map_name_never_a_path(lidar, args, expect):
    problems = sp.plan_problems(plan(lidar, [{"id": "save", "primitive": "save_map", "args": args}], commit="save"),
                                lidar)
    assert any(expect in p for p in problems), problems


def test_save_map_with_a_name_passes(lidar):
    good = plan(lidar, [{"id": "save", "primitive": "save_map", "args": {"name": "map_1"}}], commit="save")
    assert sp.plan_problems(good, lidar) == []


def test_choose_is_a_local_step_that_carries_the_choice(lidar):
    choose = {"id": "choose_1", "primitive": "choose",
              "args": {"candidate": "c1_0", "source": "llm", "est_gain": 3364, "path_len_m": 1.25,
                       "rationale": "largest unknown region, short path"}}
    assert "choose" in sp.LOCAL_STEPS
    bad = plan(lidar, [{**choose, "args": {**choose["args"], "pose": {"x": 1.0}}}], commit="choose_1")
    assert any("local step args must be short scalars" in p for p in sp.plan_problems(bad, lidar))
    assert sp.plan_problems(plan(lidar, [choose], commit="choose_1"), lidar) == []


# ------------------------------------------------------------------ A11: peer steps and gripper_set


@pytest.fixture(scope="module")
def gripper():
    return load_body(REPO / "robots", "gripper_01", "laptop")


def peer_steps(robot="camera_01", sensor="camera", timeout_ms=700):
    args = {"robot": robot, "sensor": sensor, "timeout_ms": timeout_ms}
    return [{"id": "pfresh", "primitive": "peer_check_fresh", "args": dict(args)},
            {"id": "psnap", "primitive": "peer_snapshot", "args": dict(args)},
            {"id": "report", "primitive": "report", "args": {}}]


def test_a_peer_snapshot_of_a_verification_source_passes(gripper):
    assert gripper.verification_sources == (("camera_01", "camera"),)
    assert sp.plan_problems(plan(gripper, peer_steps(), skill="pick_object"), gripper) == []


def test_gripper_set_on_a_body_with_a_gripper_passes(gripper):
    steps = [{"id": "close", "primitive": "gripper_set", "args": {"open": False}},
             {"id": "report", "primitive": "report", "args": {}}]
    assert sp.plan_problems(plan(gripper, steps, skill="pick_object"), gripper) == []


@pytest.mark.parametrize("change, expect", [
    (lambda s: peer_steps(robot="lidar_01"), "lidar_01 camera is not a verification source"),
    (lambda s: peer_steps(sensor="lidar"), "camera_01 lidar is not a verification source"),
    (lambda s: peer_steps(robot="gripper_01"), "gripper_01 camera is not a verification source"),
    (lambda s: peer_steps(timeout_ms=0), "timeout_ms 0 must be an integer"),
    (lambda s: peer_steps(timeout_ms=10 ** 9), "timeout_ms 1000000000 must be an integer"),
    (lambda s: peer_steps(timeout_ms=1.5), "timeout_ms 1.5 must be an integer"),
    (lambda s: peer_steps(timeout_ms=True), "timeout_ms True must be an integer"),
    (lambda s: [dict(s[0], args={**s[0]["args"], "topic": "/cmd_vel"})] + s[1:], "unknown arg topic"),
    (lambda s: [dict(s[0], args={"robot": "camera_01", "sensor": "camera"})] + s[1:], "missing arg timeout_ms"),
    (lambda s: s[1:], "consumes camera_01 camera before a peer_check_fresh of camera_01 camera"),
    (lambda s: [s[1], s[0], s[2]], "consumes camera_01 camera before a peer_check_fresh of camera_01 camera"),
    (lambda s: [dict(s[0], primitive="peer_publish")] + s[1:], "unknown primitive peer_publish"),
])
def test_bad_peer_steps_are_rejected(gripper, change, expect):
    problems = sp.plan_problems(plan(gripper, change(peer_steps()), skill="pick_object"), gripper)
    print("REJECTED:", problems)
    assert any(expect in p for p in problems), problems


def test_a_body_without_verification_sources_takes_no_peer_step(lidar):
    assert lidar.verification_sources == ()
    problems = sp.plan_problems(plan(lidar, peer_steps()), lidar)
    assert any("camera_01 camera is not a verification source" in p for p in problems), problems


def test_a_peer_snapshot_needs_a_camera_source(gripper):
    """A verification source that is a lidar can be read, never snapshotted."""
    class LidarSourced:
        verification_sources = (("lidar_01", "lidar"),)

        def __getattr__(self, name):
            return getattr(gripper, name)
    lidar_source = LidarSourced()
    steps = peer_steps(robot="lidar_01", sensor="lidar")
    problems = sp.plan_problems(plan(gripper, steps, skill="pick_object"), lidar_source)
    assert any("peer_snapshot needs a camera source, not lidar" in p for p in problems), problems
    assert sp.plan_problems(plan(gripper, steps[:1] + steps[2:], skill="pick_object"), lidar_source) == []
