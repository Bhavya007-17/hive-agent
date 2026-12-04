"""A9: the fleet report (hive docs/instance-agent-contract.md "Fleet report" at the pinned commit).

Per robot: the capabilities block of an instance (core/report.py over each skill's report in skills/*), one test per
field, the stale-sensor robot among them; the status reply around it (no battery_pct, location_id null when
unknown). The fleet: the fleet block and an unreachable robot (hive_side/fleet_supervisor.py). Real laptop bodies,
a temp arena (the real perception section + teach entries made here)."""
import shutil
from pathlib import Path

import pytest

from agent_stubs import FakeCar, StubBody
from hive_agent.body import load_body
from hive_agent.core import acceptance, report
from hive_agent.core.health import HealthView, LocalizationState
from hive_agent.core.instance import Instance
from hive_agent.hive_side.fleet_supervisor import Aggregator, unreachable_status
from hive_agent.skills import base, registry
from hive_agent.teach import store
from teach_builders import approach_entry, area_entry, floor_entry, place_entry, route_entry, set_camera_epoch

REPO = Path(__file__).resolve().parents[2]
LIDAR, CAMERA, GRIPPER = "lidar_01", "camera_01", "gripper_01"
EPOCH = 3
LISTS = ("areas", "routes", "places", "map_areas", "place_locations")
READY = {"ready": True, "code": None, "reason": None}


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    (r / "arena" / "arena.laptop.yaml").write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    store.write_entry(r, "laptop", "routes", "pickup_corridor", LIDAR, route_entry())
    store.write_entry(r, "laptop", "places", "dropoff_zone", LIDAR, place_entry(epoch=EPOCH))
    store.write_entry(r, "laptop", "places", "pickup_zone", LIDAR, place_entry(epoch=EPOCH - 1))  # an older map
    topic = env_of(r, CAMERA).sensor("camera")[1]
    store.write_entry(r, "laptop", "areas", "work_area", CAMERA, area_entry(topic=topic))
    store.write_entry(r, "laptop", "areas", "pickup_zone", CAMERA, area_entry())  # taught on another camera topic
    set_camera_epoch(r, CAMERA)   # the camera stands where its areas were taught (A13)
    return r


def env_of(root, robot):
    body = load_body(REPO / "robots", robot, "laptop")
    return base.SkillEnv(robot_id=robot, body=body, profile="laptop", root=root)


def instance(root, robot):
    env = env_of(root, robot)
    return Instance(robot_id=robot, body=env.body, profile="laptop", car_factory=FakeCar(), root=root,
                    skills=registry.table(env))


def health(*fresh, localization=LocalizationState(True, EPOCH, 0.05), problems=(), mode="idle"):
    return HealthView(tuple(problems), mode, frozenset(fresh), localization, "" if localization else "no pose yet")


def caps(root, robot, view):
    return instance(root, robot).capabilities(view)


# ------------------------------------------------------------------ the fleet block (refusals first)


@pytest.mark.parametrize("profile, commit", [("sim", "abc1234"), (None, "abc1234"), ("laptop", ""),
                                             ("laptop", None), ("laptop", "x" * 81)])
def test_the_fleet_block_refuses_an_unknown_profile_or_commit(profile, commit):
    with pytest.raises(ValueError):
        report.fleet_block(profile, commit)


@pytest.mark.parametrize("profile, evidence", [("laptop", "emulated"), ("desktop", "real")])
def test_the_fleet_block_names_kind_profile_evidence_and_commit(profile, evidence):
    assert report.fleet_block(profile, "abc1234") == {
        "schema": "hive.fleet-report.v1", "kind": "hive_agent", "profile": profile, "evidence": evidence,
        "agent_commit": "abc1234"}


def test_the_supervisor_status_carries_the_fleet_block():
    block = report.fleet_block("laptop", "abc1234")
    agg = Aggregator(["robot_s1"], fleet=block)
    out = agg.status({"robot_s1": {"robot_id": "robot_s1", "location_id": None, "current_attempt_id": None}})
    assert out["fleet"] == block and set(out) == {"run_id", "active", "robots", "fleet"}
    assert "fleet" not in Aggregator(["robot_s1"]).status({})  # the pure aggregator without one (fake-fleet shape)


# ------------------------------------------------------------------ skills: only what the body serves


def test_a_robot_reports_only_the_skills_its_body_serves(root):
    view = health("lidar", "camera")
    assert set(caps(root, LIDAR, view)["skills"]) == {"map_area", "navigate_to", "scan_route"}
    assert set(caps(root, CAMERA, view)["skills"]) == {"capture_image", "inspect_area", "search_object",
                                                       "approach_object", "find_object", "pursue_goal"}  # B4
    # navigate_to is served on its tracked localization (A10), pick_object / place_object on its verification
    # source's camera (A11), with no place taught for it here
    gripper = caps(root, GRIPPER, view)
    assert set(gripper["skills"]) == {"navigate_to", "pick_object", "place_object"}
    assert all(gripper[k] == [] for k in LISTS)


def test_a_tracked_robot_lists_its_taught_places_of_the_observer_epoch(root):
    store.write_entry(root, "laptop", "places", "pickup_zone", GRIPPER, place_entry(epoch=EPOCH))
    store.write_entry(root, "laptop", "places", "dropoff_zone", GRIPPER, place_entry(epoch=EPOCH - 1))  # old epoch
    gripper = caps(root, GRIPPER, health())
    assert gripper["skills"]["navigate_to"] == READY and gripper["places"] == ["pickup_zone"]
    lost = caps(root, GRIPPER, health(localization=None))
    assert lost["skills"]["navigate_to"]["code"] == "LOCALIZATION_INVALID" and lost["places"] == []


def test_the_block_has_the_contract_shape(root):
    out = caps(root, LIDAR, health("lidar"))
    assert out["schema"] == "hive.capabilities.v1" and set(out) == {"schema", "skills", *LISTS}
    assert all(set(entry) == {"ready", "code", "reason"} for entry in out["skills"].values())


def test_ready_skills_carry_no_code_or_reason(root):
    assert caps(root, LIDAR, health("lidar"))["skills"] == {"map_area": READY, "navigate_to": READY,
                                                             "scan_route": READY}
    # B4: the agent skills read the calibration (robots/, no self overlay: calibration due) and the policy
    shutil.copytree(REPO / "robots", root / "robots", ignore=shutil.ignore_patterns("*.self.yaml"))
    shutil.copy(REPO / "arena" / "policy.yaml", root / "arena" / "policy.yaml")
    skills = caps(root, CAMERA, health("camera"))["skills"]
    assert {k: v for k, v in skills.items() if k not in ("find_object", "pursue_goal")} == {
        "capture_image": READY, "inspect_area": READY, "search_object": READY,
        "approach_object": {"ready": False, "code": "approach_untaught",
                            "reason": skills["approach_object"]["reason"]}}
    # B4: the agent skills wait for the robot's self-calibration (no overlay here)
    assert skills["find_object"]["code"] == skills["pursue_goal"]["code"] == "calibration_due"
    topic = env_of(root, CAMERA).sensor("camera")[1]
    store.write_approach(root, "laptop", CAMERA, approach_entry(topic=topic))   # A13: its stop taught
    assert caps(root, CAMERA, health("camera"))["skills"]["approach_object"] == READY


def test_a13_skills_are_not_ready_while_the_car_moves_and_carry_no_list(root):
    store.write_approach(root, "laptop", CAMERA, approach_entry(topic=env_of(root, CAMERA).sensor("camera")[1]))
    out = caps(root, CAMERA, health("camera", mode="timed"))
    for name in ("search_object", "approach_object"):
        assert out["skills"][name]["code"] == "not_ready" and "not stationary" in out["skills"][name]["reason"]
    assert set(out) == {"schema", "skills", *LISTS}   # no list of their own: the labels are the arena's


# ------------------------------------------------------------------ ready false: the code a goal would get now


def test_a_stale_sensor_robot_shows_its_skills_not_ready_SENSOR_STALE(root):
    skills = caps(root, CAMERA, health())["skills"]  # the camera has no fresh message in the cached snapshot
    for name in ("capture_image", "inspect_area", "search_object"):
        assert skills[name]["ready"] is False and skills[name]["code"] == "SENSOR_STALE"
        assert "camera" in skills[name]["reason"]
    lidar = caps(root, LIDAR, health())["skills"]
    assert lidar["scan_route"]["code"] == "SENSOR_STALE"
    assert lidar["map_area"] == READY and lidar["navigate_to"] == READY  # localization is fresh: not lidar-bound


@pytest.mark.parametrize("skill, params, view", [
    ("capture_image", {"area_id": "work_area"}, health()),
    ("scan_route", {"route_id": "pickup_corridor"}, health()),
    ("navigate_to", {"location_id": "dropoff_zone"}, health("lidar", localization=None)),
    ("navigate_to", {"location_id": "dropoff_zone"}, health("lidar", localization=LocalizationState(False, EPOCH, None))),
    ("map_area", {"area_id": "arena"}, health("lidar", localization=None)),
])
def test_the_code_and_reason_are_what_acceptance_gives_a_taught_goal_now(root, skill, params, view):
    robot = CAMERA if skill == "capture_image" else LIDAR
    inst = instance(root, robot)
    rejection = inst.catalog.precheck(skill, params, view)
    entry = inst.capabilities(view)["skills"][skill]
    assert rejection is not None and entry == {"ready": False, "code": rejection[0], "reason": rejection[1]}


@pytest.mark.parametrize("view, code, words", [
    (health("lidar", mode="override"), "manual_override", "manual override"),
    (health("lidar", problems=("guard: no /hive/guard_state",)), "not_ready", "guard: no /hive/guard_state"),
])
def test_override_and_health_problems_make_every_skill_not_ready(root, view, code, words):
    skills = caps(root, LIDAR, view)["skills"]
    assert all(e["ready"] is False and e["code"] == code and words in e["reason"] for e in skills.values())


def test_lost_localization_leaves_scan_route_ready(root):
    skills = caps(root, LIDAR, health("lidar", localization=None))["skills"]
    assert skills["scan_route"] == READY
    assert skills["navigate_to"]["code"] == "LOCALIZATION_INVALID" and skills["map_area"]["code"] == "LOCALIZATION_INVALID"


def test_a_missing_arena_makes_every_skill_not_ready(root):
    (root / "arena" / "arena.laptop.yaml").unlink()
    out = caps(root, LIDAR, health("lidar"))
    assert all(e["ready"] is False and e["code"] == "not_ready" and e["reason"].startswith("arena:")
               for e in out["skills"].values())
    assert all(out[k] == [] for k in LISTS)


def test_readiness_follows_the_acceptance_order():
    """acceptance.readiness is decide's skill rules without the params, in decide's order."""
    class Cat:
        def __init__(self, has=True, implemented=True, unknown=()):
            self._has, self._impl, self._unknown = has, implemented, unknown

        def has(self, skill):
            return self._has

        def implemented(self, skill):
            return self._impl

        def unknown_evidence(self, skill):
            return self._unknown

    stale = ("SENSOR_STALE", "lidar: stale")
    sick = health(mode="override", problems=("snapshot stale",))
    assert acceptance.readiness("s", catalog=Cat(has=False), health=sick, precheck=stale).code == "unsupported_skill"
    assert acceptance.readiness("s", catalog=Cat(implemented=False), health=sick, precheck=stale).code == \
        "unsupported_skill"
    assert acceptance.readiness("s", catalog=Cat(unknown=("x.y",)), health=sick, precheck=stale).code == \
        "manual_override"
    assert acceptance.readiness("s", catalog=Cat(unknown=("x.y",)), health=health(), precheck=stale).as_dict() == \
        {"code": "not_ready", "message": "s needs evidence that is unknown: x.y"}
    assert acceptance.readiness("s", catalog=Cat(), health=health(problems=("p",)), precheck=stale).code == \
        "SENSOR_STALE"
    assert acceptance.readiness("s", catalog=Cat(), health=health(problems=("p",)), precheck=None).message == \
        "health: p"
    assert acceptance.readiness("s", catalog=Cat(), health=health(), precheck=None) is None


def test_a_skill_report_that_raises_is_not_ready(root):
    inst = instance(root, LIDAR)
    inst.catalog = type(inst.catalog)(inst.body, conformance=False, implemented={"scan_route": lambda p: None},
                                      reports={"scan_route": lambda view: 1 / 0})
    entry = inst.capabilities(health("lidar"))["skills"]["scan_route"]
    assert entry["ready"] is False and entry["code"] == "not_ready" and "ZeroDivisionError" in entry["reason"]


# ------------------------------------------------------------------ the id lists


def test_areas_lists_the_areas_taught_on_the_bodys_camera(root):
    assert caps(root, CAMERA, health("camera"))["areas"] == ["work_area"]  # pickup_zone: taught on another topic


def test_routes_lists_the_routes_taught_on_this_profile(root):
    assert caps(root, LIDAR, health("lidar"))["routes"] == ["pickup_corridor"]


@pytest.mark.parametrize("localization, places", [
    (LocalizationState(True, EPOCH, 0.05), ["dropoff_zone"]),
    (LocalizationState(True, EPOCH - 1, 0.05), ["pickup_zone"]),
    (LocalizationState(False, EPOCH, None), []),
    (None, []),
])
def test_places_lists_the_taught_places_valid_in_the_current_epoch(root, localization, places):
    assert caps(root, LIDAR, health("lidar", localization=localization))["places"] == places


def test_map_areas_lists_perception_map_area_areas(root):
    assert caps(root, LIDAR, health("lidar"))["map_areas"] == ["arena"]


def test_place_locations_need_a_verification_source_that_sees_them(root):
    lists = [caps(root, r, health("lidar", "camera"))["place_locations"] for r in (LIDAR, CAMERA, GRIPPER)]
    assert lists == [[], [], []]  # no floor taught, and the gripper's source body is not under this root
    shutil.copytree(REPO / "robots", root / "robots")  # the verification source's body (camera_01) loads from the root
    topic = env_of(root, CAMERA).sensor("camera")[1]
    store.write_floor(root, "laptop", CAMERA, floor_entry(topic=topic))
    for loc in ("work_area", "pickup_zone", "dropoff_zone"):  # pickup_zone's area: another topic; dropoff: no area
        store.write_entry(root, "laptop", "places", loc, GRIPPER, place_entry(epoch=EPOCH))
    gripper = caps(root, GRIPPER, health("camera"))
    assert gripper["place_locations"] == ["work_area"]
    assert gripper["places"] == ["dropoff_zone", "pickup_zone", "work_area"]  # navigate_to: every taught place
    assert caps(root, LIDAR, health("lidar"))["place_locations"] == []  # no place_object on the lidar body
    assert caps(root, GRIPPER, health("camera", localization=None))["place_locations"] == []


def test_a_robot_lists_no_ids_for_skills_it_does_not_serve(root):
    store.write_entry(root, "laptop", "routes", "pickup_corridor", CAMERA, route_entry())  # taught, never served
    out = caps(root, CAMERA, health("camera", "lidar"))
    assert out["routes"] == [] and out["places"] == [] and out["map_areas"] == []


# ------------------------------------------------------------------ the status reply around it


def test_status_carries_capabilities_no_battery_pct_and_location_id_null_when_unknown(root):
    st = instance(root, LIDAR).status()
    assert "battery_pct" not in st and st["battery_measured"] is False
    # the laptop overlay's places.parked_at (emulated evidence: the emulator's start pose), never a default place
    assert st["location_id"] == load_body(REPO / "robots", LIDAR, "laptop").parked_at == "lidar_post"
    assert st["capabilities"]["schema"] == "hive.capabilities.v1"
    # no health snapshot yet: every served skill is not ready, with the reason
    assert all(e["ready"] is False for e in st["capabilities"]["skills"].values())
    unknown = Instance(robot_id="robot_s1", body=StubBody("robot_s1", parked_at=None), profile="laptop",
                       car_factory=FakeCar(), root=root)
    assert load_body(REPO / "robots", LIDAR, "desktop").parked_at is None  # the real car's: unknown
    assert unknown.status()["location_id"] is None


def test_an_unreachable_robot_offers_nothing():
    agg = Aggregator(["robot_s1"])
    last = {"robot_id": "robot_s1", "location_id": None, "current_attempt_id": None,
            "capabilities": {"schema": "hive.capabilities.v1", "skills": {"scan_route": READY},
                             "areas": [], "routes": ["pickup_corridor"], "places": [], "map_areas": [],
                             "place_locations": []}}
    agg.status({"robot_s1": last})
    out = agg.status({"robot_s1": TimeoutError("no reply")})["robots"]["robot_s1"]["capabilities"]
    assert out["skills"] == {"scan_route": {"ready": False, "code": "unreachable", "reason": "no reply"}}
    assert all(out[k] == [] for k in LISTS) and out["schema"] == "hive.capabilities.v1"
    assert agg.status({"robot_s1": {"robot_id": "robot_s1", "location_id": None,
                                    "current_attempt_id": None}})["robots"]["robot_s1"].get("capabilities") is None
    never = unreachable_status("robot_s2", None, "no reply")["capabilities"]
    assert never["skills"] == {} and all(never[k] == [] for k in LISTS)
