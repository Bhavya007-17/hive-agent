"""Tests for hive_agent.policy: arena/policy.yaml (hive.policy.v1), the one file of every mission number (Phase B0).

Falsification first: each rule is shown refusing a deliberately bad file written to tmp_path; then a minimal file
loads, and the real arena/policy.yaml holds every number Phase B0 names. Its speed caps equal the caps every body
file carries today (the cmd guard still reads those).
"""
from pathlib import Path

import pytest
import yaml

from hive_agent.policy import SCHEMA, PolicyError, load_policy, policy_path

REPO = Path(__file__).resolve().parents[2]


def entry(value, why="test why"):
    return {"value": value, "why": why}


def doc(policy=None, **top):
    data = {"schema": SCHEMA, "policy": {"mission": {"radius_m": entry(4.0)}} if policy is None else policy}
    return {**data, **top}


def write(tmp_path, data):
    path = tmp_path / "policy.yaml"
    text = data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False)
    path.write_text(text, encoding="utf-8")
    return path


REJECTED = [
    pytest.param(lambda: "schema: hive.policy.v1\nschema: hive.policy.v1\npolicy: {}\n", "duplicate key 'schema'",
                 id="duplicate_key"),
    pytest.param(lambda: "policy: [\n", "invalid YAML", id="not_yaml"),
    pytest.param(lambda: ["schema"], "top level must be a mapping, got list", id="top_level_list"),
    pytest.param(lambda: "", "top level must be a mapping, got null", id="empty_file"),
    pytest.param(lambda: doc(schema="hive.policy.v2"), "schema must be 'hive.policy.v1'", id="wrong_schema"),
    pytest.param(lambda: {"policy": doc()["policy"]}, "missing key 'schema'", id="without_schema"),
    pytest.param(lambda: {"schema": SCHEMA}, "missing key 'policy'", id="without_policy"),
    pytest.param(lambda: doc(profile="laptop"), "unknown key 'profile' at top level", id="unknown_top_key"),
    pytest.param(lambda: doc(policy={}), "policy must be a non-empty mapping", id="policy_empty"),
    pytest.param(lambda: doc(policy={"mission": {}}), "policy.mission must be a non-empty mapping", id="group_empty"),
    pytest.param(lambda: doc(policy={"radius_m": entry(4.0)}), "policy.radius_m: an entry needs a group",
                 id="entry_without_group"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": 4.0}}),
                 "policy.mission.radius_m must be an entry {value, why} or a group", id="bare_number"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": {"value": 4.0}}}), "policy.mission.radius_m: missing key 'why'",
                 id="entry_without_why"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": {"why": "x"}}}),
                 "policy.mission.radius_m: missing key 'value'", id="entry_without_value"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": {**entry(4.0), "unit": "m"}}}),
                 "policy.mission.radius_m: unknown key 'unit' (allowed: value, why)", id="entry_unknown_key"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": entry(4.0, why=" ")}}),
                 "policy.mission.radius_m: why must be one line of text", id="why_blank"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": entry(4.0, why="two\nlines")}}),
                 "policy.mission.radius_m: why must be one line of text", id="why_two_lines"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": entry(4.0, why=5)}}),
                 "policy.mission.radius_m: why must be one line of text", id="why_number"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": entry(True)}}),
                 "policy.mission.radius_m: value must be a finite number, got bool True", id="value_bool"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": entry("4")}}), "value must be a finite number",
                 id="value_string"),
    pytest.param(lambda: doc(policy={"mission": {"radius_m": entry(None)}}), "value must be a finite number",
                 id="value_null"),
    pytest.param(lambda: doc(policy={"vantage": {"band_m": entry([0.8, 1.2])}}), "value must be a finite number",
                 id="value_list"),
    pytest.param(lambda: "schema: hive.policy.v1\npolicy: {mission: {radius_m: {value: .nan, why: x}}}\n",
                 "value must be a finite number", id="value_nan"),
    pytest.param(lambda: doc(policy={"Mission": {"radius_m": entry(4.0)}}), "policy: name 'Mission' must match",
                 id="group_name_upper_case"),
    pytest.param(lambda: doc(policy={"mission": {"radius-m": entry(4.0)}}), "policy.mission: name 'radius-m' must match",
                 id="entry_name_dash"),
]


@pytest.mark.parametrize("build, expect", REJECTED)
def test_policy_file_rejected(tmp_path, build, expect):
    with pytest.raises(PolicyError) as info:
        load_policy(write(tmp_path, build()))
    print(f"REFUSED: {info.value}")
    assert expect in str(info.value), str(info.value)


def test_missing_policy_file_refused(tmp_path):
    with pytest.raises(PolicyError, match="cannot read"):
        load_policy(tmp_path / "arena" / "policy.yaml")


def test_every_problem_of_a_file_is_reported_at_once(tmp_path):
    bad = doc(policy={"mission": {"radius_m": entry(True), "time_budget_s": entry(300, why="")}}, extra=1)
    with pytest.raises(PolicyError) as info:
        load_policy(write(tmp_path, bad))
    assert len(info.value.problems) == 3, info.value.problems


# ---------------------------------------------------------------- loads (after the rejections)


def test_a_minimal_file_loads_and_answers_by_dotted_key(tmp_path):
    policy = load_policy(write(tmp_path, doc(policy={"mission": {"radius_m": entry(4.0), "time_budget_s": entry(300)},
                                                     "speed_caps": {"wheeled_ground": {"v_max_mps": entry(0.3)}}})))
    assert policy.keys() == ("mission.radius_m", "mission.time_budget_s", "speed_caps.wheeled_ground.v_max_mps")
    assert policy.value("mission.time_budget_s") == 300 and policy.why("mission.radius_m") == "test why"
    assert "mission.radius_m" in policy and "mission" not in policy and "mission.radius" not in policy
    with pytest.raises(KeyError, match="mission.path_budget_m"):
        policy.value("mission.path_budget_m")


def test_policy_path_is_one_file_for_both_profiles():
    assert policy_path(REPO) == REPO / "arena" / "policy.yaml"


# ---------------------------------------------------------------- the real arena/policy.yaml

B0_NUMBERS = {
    "speed_caps.wheeled_ground.v_max_mps": 0.30,
    "speed_caps.wheeled_ground.w_max_radps": 2.5,
    "approach.stop_distance_m": 0.35,
    "mission.time_budget_s": 300,
    "mission.radius_m": 4.0,
    "mission.path_budget_m": 20.0,
    "scan.step_deg": 45,
    "map_area.radius_m": 3.0,
    "calibration.max_age_h": 12,
    "vantage.min_m": 0.8,
    "vantage.max_m": 1.2,
    "grasp.pre_grasp_m": 0.35,
    "grasp.grab_retries": 2,
    "vision.colour_name_share": 0.5,
}


def test_the_real_policy_holds_every_number_phase_b0_names():
    policy = load_policy(policy_path(REPO))
    assert set(B0_NUMBERS) | {"depth_bumper.margin_m"} <= set(policy.keys())
    for key, value in B0_NUMBERS.items():
        assert policy.value(key) == value, key
    assert policy.value("depth_bumper.margin_m") > 0  # the phase names the key, DECISIONS gives the number
    assert policy.value("vantage.min_m") < policy.value("vantage.max_m")
    assert all(policy.why(key).strip() and "\n" not in policy.why(key) for key in policy.keys())


def test_the_policy_speed_caps_equal_every_body_file_safety():
    """The cmd guard reads each body's safety group; the policy's per-morphology caps must say the same."""
    policy = load_policy(policy_path(REPO))
    bodies = [p for p in sorted((REPO / "robots").glob("*.yaml")) if "." not in p.name[: -len(".yaml")]]
    assert bodies
    for path in bodies:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        caps = {name: policy.value(f"speed_caps.{data['morphology']}.{name}") for name in ("v_max_mps", "w_max_radps")}
        assert {name: data["safety"][name] for name in caps} == caps, path.name
