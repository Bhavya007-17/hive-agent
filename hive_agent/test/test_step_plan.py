"""hive.step-plan.v1 and its validator, against the real laptop bodies. The validator is shown rejecting each bad
plan (unknown primitive, a primitive the body lacks, an over-limit arg, a sensor read before check_fresh, a commit
point that names no step, another body) before it approves the skills' own templates."""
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
    p = plan(lidar, scan_steps())
    assert sp.StepPlan.model_validate_json(p.model_dump_json()) == p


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
