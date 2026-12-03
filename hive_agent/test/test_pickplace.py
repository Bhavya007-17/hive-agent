"""A11: pick_object / place_object (skills/pickplace.py). The verifiers first (pure: held, missed, unknown; released,
unknown), the approach geometry, the prechecks and the fleet report's place_locations, then whole attempts against
a fake world: the gripper car on its tracked pose, the block, and camera_01's view of both rendered as PNG frames
through a read-only peer session. Real laptop bodies and arena perception, a temp arena with the teach entries made
here. Emulator truth never reaches the skill: the world answers reads, missions, publishes and snapshots only."""
import asyncio
import dataclasses
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pydantic
import pytest

from hive_agent.act.agenticros import GUARD_TIMED_TOPIC, MissionResult, Snapshot
from hive_agent.body import load_body
from hive_agent.core.health import GUARD_STATE_TOPIC, HealthView, LocalizationState
from hive_agent.core.skills import SkillContext
from hive_agent.skills import base, navigate, pickplace as pp, registry
from hive_agent.teach import model, store
from hive_agent.skills import camera_pose
from teach_builders import area_entry, floor_entry, floor_project, place_entry, set_camera_epoch

REPO = Path(__file__).resolve().parents[2]
ROBOT, SOURCE = "gripper_01", "camera_01"
CAMERA_TOPIC = "/camera/camera/color/image_raw"
POSE_TOPIC, STATE_TOPIC = "/hive/robot_pose", "/hive/localization_state"
TRACK_TOPIC = "/hive/track_state"
GRIPPER_TOPIC = "/gripper_open"
EPOCH = 3
BLOCK = (3.4, 2.4)
OID = "red_block_1"
PICKUP = ((3.0, 2.0), (3.8, 2.0), (3.8, 2.8), (3.0, 2.8))  # pickup_zone's rect on the floor
PICKUP_PX = [list(floor_project(x, y)) for x, y in PICKUP]
PLACE_POSE = (3.2, 1.7, 0.6)  # the gripper's taught pickup_zone pose
JAW_C = 0.17  # the laptop body's (jaw_x_min_m + jaw_x_max_m) / 2
PICK = {"standoff_m": 0.15, "arrival_xy_m": 0.15, "max_final_m": 0.45, "final_tol_m": 0.02, "heading_tol_rad": 0.08,
        "backoff_m": 0.25, "jaw_radius_m": 0.075, "max_turns": 3, "max_moves": 5, "move_max_s": 2.5, "pose_reads": 3,
        "path_timeout_ms": 10000, "nav_timeout_ms": 60000}
PLACE = {"arrival_xy_m": 0.15, "backoff_m": 0.25, "jaw_radius_m": 0.075, "final_tol_m": 0.02, "max_moves": 5,
         "move_max_s": 2.5, "pose_reads": 3}


# ------------------------------------------------------------------ params (refusals first)


@pytest.mark.parametrize("changes", [{"jaw_radius_m": 0.09}, {"final_tol_m": 0.03, "jaw_radius_m": 0.075},
                                     {"backoff_m": 0.2}, {"heading_tol_rad": 0.6}, {"max_turns": 0},
                                     {"move_max_s": 3.5}, {"pose_reads": True}, {"standoff_m": 0},
                                     {"jaw_radius_m": 0.01, "final_tol_m": 0.08}])
def test_pick_params_refuse_a_jaw_that_could_meet_the_old_spot_and_out_of_range_values(changes):
    with pytest.raises(pydantic.ValidationError):
        model.PickParams.model_validate({**PICK, **changes})


def test_the_laptop_pick_params_pass():
    p = model.PickParams.model_validate(PICK)
    assert 2 * p.jaw_radius_m + p.final_tol_m < model.MOVED_FRACTION * p.backoff_m


@pytest.mark.parametrize("changes", [{"jaw_radius_m": 0.2}, {"jaw_radius_m": 0.08}, {"final_tol_m": 0.03},
                                     {"final_tol_m": 0}, {"jaw_radius_m": 0.01, "final_tol_m": 0.08}, {"max_moves": 9},
                                     {"backoff_m": -0.25}])
def test_place_params_refuse_a_jaw_a_released_object_would_not_clear(changes):
    with pytest.raises(pydantic.ValidationError):
        model.PlaceParams.model_validate({**PLACE, **changes})


def test_the_laptop_place_params_pass():
    p = model.PlaceParams.model_validate(PLACE)
    assert 2 * p.jaw_radius_m + p.final_tol_m < model.MOVED_FRACTION * p.backoff_m


def test_the_laptop_arena_sets_pick_and_place_up():
    view = store.load_view(REPO, "laptop")
    assert view.perception.pick == model.PickParams.model_validate(PICK)
    assert view.perception.place == model.PlaceParams.model_validate(PLACE)
    assert view.perception.inspect_area.hsv_profiles["red"].s_min == 150  # the car body (S ~113) is not red


# ------------------------------------------------------------------ the object's label


@pytest.mark.parametrize("oid, label", [("red_block_1", "red_block"), ("red_block_12", "red_block"),
                                        ("red_block", "red_block"), ("blue_block_3", "blue_block"),
                                        ("red_blocks_1", None), ("red_block_", None), ("red_block_1x", None),
                                        ("purple_block_1", None), ("", None)])
def test_an_objects_label_is_a_known_label_or_label_n(oid, label):
    assert pp.label_of(oid, {"red_block": "red", "blue_block": "blue"}) == label


def test_the_longest_label_wins():
    assert pp.label_of("red_block_1", {"block": "blue", "red_block": "red"}) == "red_block"
    assert pp.label_of("block_1", {"block": "blue", "red_block": "red"}) == "block"


# ------------------------------------------------------------------ held_verdict (the pick's verifier)

JAW, SPOT = (3.4, 2.15), (3.4, 2.4)


def held(blobs, back_m=0.25, jaw=JAW, spot=SPOT):
    return pp.held_verdict(blobs, jaw, spot, back_m, 0.25, 0.075)


def test_held_needs_the_blob_at_the_jaw_gone_from_its_spot_and_the_car_backed_off():
    verdict, why = held([(3.41, 2.16)])
    assert verdict == pp.HELD and "jaw" in why


@pytest.mark.parametrize("blobs, back_m, verdict, words", [
    ([(3.4, 2.4)], 0.25, pp.MISSED, "spot"),                     # slipped: the block stayed where it was
    ([(3.41, 2.39)], 0.25, pp.MISSED, "spot"),
    ([], 0.25, pp.UNKNOWN, "no blob"),                           # occluded: not seen at all
    ([(3.41, 2.16)], 0.17, pp.UNKNOWN, "car"),                    # the tracker: the car did not back off enough
    ([(3.41, 2.16)], None, pp.UNKNOWN, "car"),                    # the tracker: unknown
    ([(3.41, 2.16), (3.39, 2.14)], 0.25, pp.UNKNOWN, "2 blobs"),  # two at the jaw: which one?
    ([(3.41, 2.16), (3.4, 2.4)], 0.25, pp.UNKNOWN, "spot"),       # one at the jaw and one still at the spot
    ([(3.6, 2.6)], 0.25, pp.UNKNOWN, "neither"),                  # somewhere else: not evidence of either
    ([(3.4, 2.4)], 0.0, pp.UNKNOWN, "car"),                       # the car never moved: a blob at the spot is no proof
])
def test_anything_short_of_both_witnesses_is_not_held(blobs, back_m, verdict, words):
    out, why = held(blobs, back_m)
    assert out == verdict and words in why


def test_a_blob_near_the_jaw_that_did_not_move_far_from_its_spot_is_not_held():
    # the car backed off, but the jaw (as the tracker puts it) is only 0.1 m from the spot: a blob between is no proof
    out, _ = held([(3.4, 2.31)], jaw=(3.4, 2.3))
    assert out == pp.UNKNOWN


# ------------------------------------------------------------------ release_verdict (the place's verifier)

POLY = [[0, 0], [100, 0], [100, 100], [0, 100]]
RELEASE_JAW, NOW_JAW = (3.4, 2.4), (3.4, 2.15)


def released(found, back_m=0.25, polygon=POLY):
    return pp.release_verdict(found, polygon, RELEASE_JAW, NOW_JAW, back_m, 0.25, 0.075)


def test_released_needs_one_blob_left_at_the_release_spot_inside_the_location_and_the_jaw_gone():
    verdict, why = released([((50, 50), (3.41, 2.39))])
    assert verdict == pp.RELEASED and "left" in why


@pytest.mark.parametrize("found, back_m, words", [
    ([((50, 50), (3.4, 2.16))], 0.25, "jaw"),                          # still attached: it went back with the jaw
    ([], 0.25, "no blob"),                                              # occluded
    ([((150, 50), (3.41, 2.39))], 0.25, "outside"),                     # at the spot, outside the location's polygon
    ([((50, 50), (3.41, 2.39))], 0.1, "car"),                           # the car did not back off
    ([((50, 50), (3.41, 2.39))], None, "car"),
    ([((50, 50), (3.41, 2.39)), ((60, 50), (3.42, 2.41))], 0.25, "2 blobs"),
    ([((50, 50), (3.41, 2.39)), ((50, 60), (3.4, 2.16))], 0.25, "jaw"),  # one left, one still at the jaw
])
def test_anything_short_of_a_clean_release_is_not_released(found, back_m, words):
    verdict, why = released(found, back_m)
    assert verdict == pp.UNKNOWN and words in why


# ------------------------------------------------------------------ the approach


def test_the_approach_crosses_the_cameras_line_of_sight_from_either_side():
    floor = floor_entry()
    h = floor["h_px_to_m"]
    sides = pp.approach_sides(h, floor_project(*BLOCK), 480, BLOCK, JAW_C + 0.15, JAW_C + 0.25)
    assert len(sides) == 2
    away = np.subtract(BLOCK, (1.9, 2.5))
    away = away / np.linalg.norm(away)
    for pre, back in sides:
        d = np.array([math.cos(pre[2]), math.sin(pre[2])])
        assert abs(float(d @ away)) < 0.03  # across the line of sight
        assert np.allclose(np.add(pre[:2], (JAW_C + 0.15) * d), BLOCK, atol=0.01)  # facing it, standoff short
        assert np.allclose(np.add(back[:2], (JAW_C + 0.25) * d), BLOCK, atol=0.01)
        assert back[2] == pre[2]
    assert {round(math.copysign(1, s[0][2]))for s in sides} == {1, -1}  # from the south and from the north


def test_no_line_of_sight_above_the_horizon():
    h = floor_entry()["h_px_to_m"]
    with pytest.raises(ValueError):
        pp.approach_sides(h, (320.0, 5.0), 480, BLOCK, 0.32, 0.42)


# ------------------------------------------------------------------ prechecks (cached state only)


def _arena_text(drop=()):
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    lines = text.splitlines()
    out, skip = [], False
    for line in lines:
        key = line.strip().split(":")[0]
        if line.startswith("  ") and not line.startswith("   ") and key in drop:
            skip = True
            continue
        if skip and line.startswith("    "):
            continue
        skip = False
        out.append(line)
    return "\n".join(out).rstrip("\n") + "\n"


def make_root(tmp_path, drop=(), area=True, floor=True, places=("pickup_zone",)):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    (r / "arena" / "arena.laptop.yaml").write_text(_arena_text(drop), encoding="utf-8")
    shutil.copytree(REPO / "robots", r / "robots")  # the verification source's body (camera_01) loads from the root
    image = {"width": 640, "height": 480, "path": "runs/teach/laptop/camera_01/pickup_zone.png", "sha256": "e" * 64}
    if area:
        store.write_entry(r, "laptop", "areas", "pickup_zone", SOURCE,
                          area_entry(polygon=PICKUP_PX, topic=CAMERA_TOPIC, image=image))
    if floor:
        store.write_floor(r, "laptop", SOURCE, floor_entry(topic=CAMERA_TOPIC))
    for loc in places:
        store.write_entry(r, "laptop", "places", loc, ROBOT, place_entry(pose=PLACE_POSE, epoch=EPOCH))
    set_camera_epoch(r, SOURCE)  # camera_01 stands where its area and floor were taught (A13)
    return r


@pytest.fixture
def root(tmp_path):
    return make_root(tmp_path, places=("pickup_zone", "dropoff_zone"))


def env_of(root):
    return base.SkillEnv(robot_id=ROBOT, body=load_body(REPO / "robots", ROBOT, "laptop"), profile="laptop",
                         root=root, runs_dir=root / "runs")


def view(carried=None, location="pickup_zone", localization=LocalizationState(True, EPOCH, 0.05), beliefs=True):
    b = {"carried_object": carried, "location_id": location} if beliefs else None
    return HealthView((), "idle", frozenset(), localization, "" if localization else "no localization state",
                      beliefs=b)


def precheck(root, skill, params, health):
    return registry.table(env_of(root))[skill][2](params, health)


def pick_check(root, health, oid=OID):
    return precheck(root, "pick_object", {"object_id": oid}, health)


def place_check(root, health, oid=OID, loc="pickup_zone"):
    return precheck(root, "place_object", {"object_id": oid, "location_id": loc}, health)


def test_the_registry_serves_pick_and_place():
    assert {"pick_object", "place_object"} <= set(registry.SKILLS)
    assert registry.RUNNERS["pick_object"] is pp.run_pick_object
    assert registry.RUNNERS["place_object"] is pp.run_place_object


@pytest.mark.parametrize("params", [{}, {"object_id": "Red"}, {"object_id": OID, "x": 1}, {"object_id": 3}])
def test_pick_params_are_exactly_an_object_id(params):
    assert registry.table(env_of(REPO))["pick_object"][0](params) is not None


@pytest.mark.parametrize("params", [{"object_id": OID}, {"object_id": OID, "location_id": "Bad"},
                                    {"object_id": OID, "location_id": "pickup_zone", "x": 1}])
def test_place_params_are_exactly_an_object_id_and_a_location_id(params):
    assert registry.table(env_of(REPO))["place_object"][0](params) is not None


@pytest.mark.parametrize("health, oid, code, words", [
    (view(beliefs=False), OID, "not_ready", "beliefs"),
    (view(carried="blue_block_1"), OID, pp.ALREADY_HOLDING, "blue_block_1"),
    (view(location=None), OID, "not_ready", "location"),
    (view(), "purple_block_1", "not_ready", "label"),
    (view(location="dropoff_zone"), OID, "not_ready", "dropoff_zone"),  # a place no camera sees: nothing to locate in
    (view(location="work_area"), OID, "not_ready", "work_area"),        # no camera_01 area there either
    (view(localization=None), OID, "LOCALIZATION_INVALID", "localization"),
    (view(localization=LocalizationState(False, EPOCH, None)), OID, "LOCALIZATION_INVALID", "not ok"),
    (view(localization=LocalizationState(True, EPOCH + 1, 0.05)), OID, "LOCALIZATION_INVALID", "epoch"),
])
def test_pick_precheck_rejects(root, health, oid, code, words):
    problem = pick_check(root, health, oid)
    assert problem is not None and problem[0] == code and words in problem[1], problem


def test_pick_precheck_needs_the_place_taught_for_this_robot(tmp_path):
    problem = pick_check(make_root(tmp_path, places=()), view())
    assert problem[0] == "PLACE_NOT_TAUGHT"


@pytest.mark.parametrize("drop, area, floor, words", [
    (("pick",), True, True, "perception.pick"),
    ((), False, True, "area"),
    ((), True, False, "floor"),
])
def test_pick_precheck_without_its_setup_is_not_ready(tmp_path, drop, area, floor, words):
    problem = pick_check(make_root(tmp_path, drop=drop, area=area, floor=floor), view())
    assert problem[0] == "not_ready" and words in problem[1], problem


def test_pick_precheck_passes_when_set_up_located_and_localized(root):
    assert pick_check(root, view()) is None


def test_pick_precheck_without_the_jaw_facts_is_not_ready(root):
    env = base.SkillEnv(robot_id=ROBOT, body=load_body(REPO / "robots", ROBOT, "desktop"), profile="laptop",
                        root=root, runs_dir=root / "runs")
    problem = registry.table(env)["pick_object"][2]({"object_id": OID}, view())
    assert problem[0] == "not_ready" and "gripper.jaw_x_min_m" in problem[1]


@pytest.mark.parametrize("health, oid, loc, code", [
    (view(beliefs=False), OID, "pickup_zone", "not_ready"),
    (view(carried=None), OID, "pickup_zone", pp.NOT_HOLDING),
    (view(carried="blue_block_1"), OID, "pickup_zone", pp.NOT_HOLDING),
    (view(carried=OID, location="dropoff_zone"), OID, "pickup_zone", pp.WRONG_LOCATION),
    (view(carried=OID, location=None), OID, "pickup_zone", pp.WRONG_LOCATION),
    (view(carried=OID, location="dropoff_zone"), OID, "dropoff_zone", pp.PLACE_UNVERIFIABLE),
    (view(carried=OID, localization=LocalizationState(False, EPOCH, None)), OID, "pickup_zone",
     "LOCALIZATION_INVALID"),
])
def test_place_precheck_rejects(root, health, oid, loc, code):
    problem = place_check(root, health, oid, loc)
    assert problem is not None and problem[0] == code, problem


def test_place_precheck_passes_when_holding_there_and_verifiable(root):
    assert place_check(root, view(carried=OID)) is None


def test_place_locations_lists_only_verifiable_places(root):
    env = env_of(root)
    _, lists = registry.table(env)["place_object"][3](view(carried=OID))
    assert lists == {"place_locations": ["pickup_zone"]}  # dropoff_zone: taught, but no camera sees it
    _, lists = registry.table(env)["place_object"][3](view(localization=LocalizationState(True, EPOCH + 1, 0.05)))
    assert lists == {"place_locations": []}  # the place belongs to another epoch


def test_place_locations_need_the_floor_too(tmp_path):
    env = env_of(make_root(tmp_path, floor=False))
    assert registry.table(env)["place_object"][3](view())[1] == {"place_locations": []}


# ------------------------------------------------------------------ A13: the source camera's pose epoch


def move_source(root):
    """camera_01 moved (a timed_move of its own): a new camera pose epoch; its area and floor no longer hold."""
    return camera_pose.bump(root / "runs", "laptop", SOURCE, "test: the camera car moved")


def test_a_pick_through_a_moved_camera_is_camera_moved(root):
    move_source(root)
    code, message = pick_check(root, view())
    assert code == "camera_moved" and "camera-home camera_01" in message


def test_a_place_through_a_moved_camera_is_unverifiable(root):
    move_source(root)
    code, message = place_check(root, view(carried=OID))
    assert code == pp.PLACE_UNVERIFIABLE and "camera-home camera_01" in message


def test_place_locations_drop_what_a_moved_camera_verifies(root):
    move_source(root)
    assert registry.table(env_of(root))["place_object"][3](view(carried=OID))[1] == {"place_locations": []}


def test_an_unknown_source_epoch_is_camera_moved(root):
    camera_pose.path_of(root / "runs", "laptop", SOURCE).unlink()
    code, message = pick_check(root, view())
    assert code == "camera_moved" and "unknown" in message


@pytest.mark.parametrize("which", ["area", "floor"])
def test_a_source_teach_from_before_epochs_is_camera_moved(tmp_path, which):
    r = make_root(tmp_path, area=which != "area", floor=which != "floor")
    if which == "area":
        image = {"width": 640, "height": 480, "path": "runs/teach/laptop/camera_01/pickup_zone.png", "sha256": "e" * 64}
        store.write_entry(r, "laptop", "areas", "pickup_zone", SOURCE,
                          area_entry(polygon=PICKUP_PX, topic=CAMERA_TOPIC, image=image, camera_epoch=None))
    else:
        store.write_floor(r, "laptop", SOURCE, floor_entry(topic=CAMERA_TOPIC, camera_epoch=None))
    code, message = pick_check(r, view())
    assert code == "camera_moved" and "teach it again" in message


def test_a_pick_whose_camera_moved_after_acceptance_fails_before_anything_moves(root, fast):
    move_source(root)
    world = World()
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == "camera_moved"
    assert not world.publishes and not world.missions


# ------------------------------------------------------------------ the fake world


def pose_msg(k, x, y, yaw):
    return {"header": {"stamp": {"sec": 3000 + k, "nanosec": 0}, "frame_id": "map"},
            "pose": {"position": {"x": x, "y": y, "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


def _ok_answer(capability, start, goal):
    out = {"success": True, "goal_status": 4, "error_code": 0, "error_msg": ""}
    if capability == "path_check":
        out["path"] = {"header": {"frame_id": "map"}, "poses": [base.map_pose(*start), base.map_pose(*goal)]}
    return MissionResult(status="ok", summary="FAKE", steps=({"id": "x", "status": "ok", "outputs": out},), raw={})


def _no_path():
    out = {"success": False, "goal_status": 6, "error_code": 208, "error_msg": "no valid path"}
    return MissionResult(status="failed", summary="FAKE", steps=({"id": "x", "status": "failed", "outputs": out},),
                         raw={})


def _goal_xyyaw(goal):
    p, q = goal["pose"]["position"], goal["pose"]["orientation"]
    return p["x"], p["y"], math.atan2(2 * q["w"] * q["z"], 1 - 2 * q["z"] * q["z"])


class World:
    """The gripper car (its tracked pose), its jaws and the blocks, as the car's own session sees them: reads of the
    pose and localization state, nav missions, publishes of the guard's timed input and the gripper. A timed move
    turns by w*duration*turn_eff, then drives v*duration*drive_eff along the heading (back_eff when reversing). A
    close holds the block whose centre is between the jaws (stuck: the jaws never move); an open lets it go.

    The tracker (A10): drop (a track reason) is what backward move drop_move (1: the first) after the jaws moved leaves
    the track in, as gated run 8's L1 and run 11's L3 back-offs (their second move: a lost or ambiguous scan,
    re-acquired unconfirmed). An unconfirmed track confirms again only on
    a backward command of at least 3 cm sent judge_s after the dropping move ended (the localizer judged that move
    by then; a command before it merges into that episode and never confirms), judge_s after the command ends.
    lost / ambiguous never confirm. guard: the cmd guard's mode. clock: the test's virtual clock (its t).

    short: Nav2 stops this far short of its goal along the goal's heading (its xy tolerance; S3's run-30b1cede arrived
    0.11 m short; negative: past it)."""

    def __init__(self, car=PLACE_POSE, blocks=(BLOCK,), *, holding=None, arrive=(0.0, 0.0, 0.0), turn_eff=0.85,
                 drive_eff=0.9, back_eff=0.9, stuck=False, blocked_yaw_sign=None, lost_after_close=False,
                 drop=None, drop_move=1, judge_s=1.2, guard="idle", clock=None, short=0.0):
        self.car, self.blocks = car, [tuple(b) for b in blocks]
        self.short = short
        self.holding = holding  # index of the block held, its offset in the car frame
        self.arrive, self.turn_eff, self.drive_eff, self.back_eff = arrive, turn_eff, drive_eff, back_eff
        self.stuck, self.blocked_yaw_sign, self.lost_after_close = stuck, blocked_yaw_sign, lost_after_close
        self.drop, self.judge_s, self.guard, self.clock = drop, judge_s, guard, clock
        self.drop_move, self.back_moves = drop_move, 0  # the backward moves after the jaws moved, so far
        self.dropped_end = self.confirm_at = None  # when the dropping move ended; when the track confirms again
        self.k, self.closed, self.opened = 0, False, False
        self.missions, self.publishes, self.reads = [], [], []
        self.effect_at_close = None  # ctx.effect_possible when the close was published
        self.ctx = None

    def _now(self):
        return self.clock.t if self.clock is not None else 0.0

    def track_reason(self):
        if self.lost_after_close and self.closed:
            return "lost"
        if self.dropped_end is None or (self.confirm_at is not None and self._now() >= self.confirm_at):
            return None
        return self.drop

    # the car's own session
    async def read(self, topic, mtype, timeout_ms):
        self.reads.append(topic)
        if topic == POSE_TOPIC:
            self.k += 1
            return SimpleNamespace(message=pose_msg(self.k, *self.car), truncated=False)
        if topic == STATE_TOPIC:
            ok = self.track_reason() is None
            return SimpleNamespace(message={"data": json.dumps({"ok": ok, "epoch": EPOCH, "age_s": 0.05})},
                                   truncated=False)
        if topic == TRACK_TOPIC:
            reason = self.track_reason()
            doc = {"schema": "hive.track-state.v1", "tracked": ROBOT, "observer": "lidar_01", "ok": reason is None,
                   "reason": reason, "epoch": EPOCH, "confirmed": reason is None, "strip_free": False,
                   "strip_m": 0.3, "lost": reason == "lost", "ambiguous": reason == "ambiguous", "confirm": None}
            return SimpleNamespace(message={"data": json.dumps(doc)}, truncated=False)
        if topic == GUARD_STATE_TOPIC:
            return SimpleNamespace(message={"data": json.dumps({"mode": self.guard})}, truncated=False)
        raise AssertionError(f"pick/place read {topic}")

    def _track_sees(self, cmd):
        """The tracker's side of one timed move published now."""
        if cmd["v"] >= 0 or not (self.closed or self.opened):
            return
        now, end = self._now(), self._now() + cmd["duration_s"]
        self.back_moves += 1
        if self.drop is not None and self.dropped_end is None and self.back_moves >= self.drop_move:
            self.dropped_end = end
        elif self.dropped_end is not None and self.confirm_at is None and self.drop == "unconfirmed" \
                and now >= self.dropped_end + self.judge_s and abs(cmd["v"]) * cmd["duration_s"] >= 0.03:
            self.confirm_at = end + self.judge_s

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        (step,) = steps
        cap, goal = step["capability"], step["inputs"]["goal"]
        target = _goal_xyyaw(goal["pose"] if cap == "nav_goal" else goal["goal"])
        self.missions.append((cap, target))
        if self.blocked_yaw_sign is not None and math.copysign(1, target[2]) == self.blocked_yaw_sign:
            reply = _no_path()
        else:
            reply = _ok_answer(cap, self.car, target)
        if cap == "nav_goal" and reply.status == "ok":
            dx, dy, dyaw = self.arrive
            dx, dy = dx - self.short * math.cos(target[2]), dy - self.short * math.sin(target[2])
            self._move_to((target[0] + dx, target[1] + dy, math.remainder(target[2] + dyaw, 2 * math.pi)))
        return mission_id, dataclasses.replace(reply, steps=tuple({**s, "id": step["id"]} for s in reply.steps))

    async def publish(self, topic, mtype, msg):
        self.publishes.append((topic, msg))
        if topic == GUARD_TIMED_TOPIC:
            cmd = json.loads(msg["data"])
            self._track_sees(cmd)
            x, y, yaw = self.car
            yaw = math.remainder(yaw + cmd["w"] * cmd["duration_s"] * self.turn_eff, 2 * math.pi)
            eff = self.drive_eff if cmd["v"] >= 0 else self.back_eff
            step = cmd["v"] * cmd["duration_s"] * eff
            self._move_to((x + step * math.cos(yaw), y + step * math.sin(yaw), yaw))
        elif topic == GRIPPER_TOPIC:
            if msg["data"] is False:
                self.closed = True
                self.effect_at_close = self.ctx.effect_possible if self.ctx is not None else None
                if not self.stuck:
                    self.holding = self._between_jaws()
            else:
                self.opened = True
                if not self.stuck:
                    self.holding = None
        else:
            raise AssertionError(f"pick/place published on {topic}")
        return True

    def _between_jaws(self):
        x, y, yaw = self.car
        for i, (bx, by) in enumerate(self.blocks):
            fx = (bx - x) * math.cos(yaw) + (by - y) * math.sin(yaw)
            fy = -(bx - x) * math.sin(yaw) + (by - y) * math.cos(yaw)
            if 0.13 <= fx <= 0.21 and abs(fy) <= 0.045:
                return i, (fx, fy)
        return None

    def _move_to(self, car):
        self.car = car
        if self.holding is not None:
            i, (fx, fy) = self.holding
            x, y, yaw = car
            self.blocks[i] = (x + fx * math.cos(yaw) - fy * math.sin(yaw), y + fx * math.sin(yaw) + fy * math.cos(yaw))

    def timed_moves(self):
        return [json.loads(m["data"]) for t, m in self.publishes if t == GUARD_TIMED_TOPIC]

    def gripper(self):
        return [m["data"] for t, m in self.publishes if t == GRIPPER_TOPIC]


def render(blocks, *, seed=0):
    """camera_01's 640x480 frame: grey noise (no colour) and one red block per floor position, its bottom row at
    the block's floor point (the floor teach maps the contact pixel of a block to its centre)."""
    rng = np.random.default_rng(seed)
    grey = rng.integers(90, 140, size=(480, 640), dtype=np.uint8)
    img = np.dstack([grey, grey, grey])
    for x, y in blocks:
        u, v = (int(round(c)) for c in floor_project(x, y))
        cv2.rectangle(img, (u - 7, v - 14), (u + 7, v), (0, 0, 220), -1)
    ok, png = cv2.imencode(".png", img)
    assert ok
    return png.tobytes()


class Peer:
    """camera_01's read-only peer session: read (the freshness check) and snapshot only, no publish. `after` is what
    the camera gives once the world's jaws moved (a close for a pick, an open for a place): ok, blackout (a black
    frame), frozen (the first frame's bytes again), occluded (the blocks are not seen), silent (no snapshot)."""

    def __init__(self, world, after="ok", before="ok"):
        self.world, self.after, self.before = world, after, before
        self.calls, self.first = [], None

    async def read(self, topic, mtype, timeout_ms):
        self.calls.append(("read", topic))
        return SimpleNamespace(message=None, truncated=True, original_size=921600)

    async def snapshot(self, *, timeout_ms=10000):
        self.calls.append(("snapshot", timeout_ms))
        moved = self.world.closed or self.world.opened
        mode = self.after if moved else self.before
        if mode == "silent":
            from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError
            raise AgenticRosError(COMMAND_EXPIRED, "ros2_camera_snapshot", "Timeout waiting for message")
        if mode == "blackout":
            ok, png = cv2.imencode(".png", np.zeros((480, 640, 3), dtype=np.uint8))
            data = png.tobytes()
        elif mode == "frozen" and self.first is not None:
            data = self.first
        else:
            data = render([] if mode == "occluded" else self.world.blocks, seed=len(self.calls))
        if self.first is None:
            self.first = data
        return Snapshot(CAMERA_TOPIC, 640, 480, "image/png", data)


@pytest.fixture
def fast(monkeypatch):
    real = asyncio.sleep

    async def instant(seconds, *args, **kwargs):
        await real(0)

    monkeypatch.setattr(asyncio, "sleep", instant)


@pytest.fixture
def clock(monkeypatch):
    """A virtual clock: every asyncio.sleep advances it at once, and navigate's polls (the guard's idle, the
    confirmation) read their deadlines from it."""
    real, c = asyncio.sleep, SimpleNamespace(t=1000.0)

    async def advance(seconds, *args, **kwargs):
        c.t += max(0.0, float(seconds))
        await real(0)

    monkeypatch.setattr(asyncio, "sleep", advance)
    monkeypatch.setattr(navigate, "time", SimpleNamespace(monotonic=lambda: c.t))
    return c


def attempt(root, skill, params, world, peer, carried=None, location="pickup_zone"):
    plans, carried_to, locations = [], [], []
    ctx = SkillContext(lambda fraction: None, world, attempt_id="1.t1.a1-test", run_id="run-test",
                       publish_plan=plans.append, health=lambda: {"problems": []},
                       beliefs=lambda: {"carried_object": carried, "location_id": location},
                       set_location=locations.append, peer=lambda source: peer if source == SOURCE else None,
                       set_carried=carried_to.append)
    world.ctx = ctx
    env = env_of(root)
    out = asyncio.run(registry.table(env)[skill][1](ctx, params))
    log = [json.loads(line) for line in
           (env.runs_dir / "run-test" / "1.t1.a1-test.jsonl").read_text(encoding="utf-8").splitlines()]
    seconds = sum(base.plan_seconds(p["steps"]) for p in plans)  # the A4 accounting of what was published
    if plans:  # every attempt that published a plan stays within the bound the timeouts gate checks
        bound = pp.elapsed_bound(env, env.view(), skill)
        assert seconds <= bound, f"the published plans take up to {seconds:.1f} s, the elapsed bound is {bound:.1f} s"
    return SimpleNamespace(out=out, plans=plans, carried=carried_to, locations=locations, log=log, ctx=ctx,
                           seconds=seconds)


def loops_cut(view, section):
    """view with section's loops cut to one move per drive, no turn and no back-off confirm drive (no
    navigate_to_tracked): the bad bound (it under-counts)."""
    policy = getattr(view.perception, section).model_copy(update={"max_moves": 1, "max_turns": 0})
    return dataclasses.replace(view, perception=view.perception.model_copy(
        update={section: policy, "navigate_to_tracked": None}))


def pick(root, world, peer=None, oid=OID):
    return attempt(root, "pick_object", {"object_id": oid}, world, peer or Peer(world))


def place(root, world, peer=None, oid=OID, loc="pickup_zone"):
    return attempt(root, "place_object", {"object_id": oid, "location_id": loc}, world, peer or Peer(world),
                   carried=oid)


def error_code(out):
    return (out.error or {}).get("code")


# ------------------------------------------------------------------ pick_object


def test_a_pick_that_holds_succeeds_on_both_witnesses(root, fast):
    world = World()
    peer = Peer(world)
    a = pick(root, world, peer)
    assert a.out.status == "succeeded", a.out
    assert a.out.result == {"object_id": OID, "held": True, "location_id": "pickup_zone"}
    assert a.carried == [OID] and world.holding is not None
    assert world.gripper() == [True, False]  # open, then close once
    assert world.effect_at_close is True  # the effect was marked before the close went out
    moves = world.timed_moves()
    assert moves and all(abs(m["v"]) <= 0.30 and abs(m["w"]) <= 2.0 and 0 < m["duration_s"] <= 2.5 for m in moves)
    assert moves[-1]["v"] < 0  # it ends backing off
    assert [c[0] for c in peer.calls if c[0] == "snapshot"] == ["snapshot"] * 3  # locate, re-observe, verify
    assert {c[0] for c in peer.calls} <= {"read", "snapshot"}  # the peer session is read-only
    assert {t for t, _ in world.publishes} <= {GUARD_TIMED_TOPIC, GRIPPER_TOPIC}
    assert a.locations == [None]  # the nav goal moved the car: its location is unknown to the nav stack
    verdict = [line for line in a.log if line["kind"] == "verdict"][-1]
    assert verdict["verdict"] == pp.HELD and verdict["back_m"] >= 0.7 * 0.25
    assert all(p["schema"] == "hive.step-plan.v1" for p in a.plans) and len(a.plans) >= 4


def test_a_pick_turns_to_face_the_object_when_nav_leaves_it_askew(root, fast):
    world = World(arrive=(0.05, -0.04, 0.9))
    a = pick(root, world)
    assert a.out.status == "succeeded", a.out
    assert any(m["w"] != 0 and m["v"] == 0 for m in world.timed_moves())


def test_a_first_face_with_the_object_beside_a_finger_is_not_arrived_with_no_turn(root, fast):
    """Nav2 stops 0.12 m past its goal (within arrival_xy_m 0.15, standoff_m 0.15) and askew: the object 0.20 m
    from the car, beside a finger. The first turn toward it would sweep the finger into it: NOT_ARRIVED, no move, the
    jaws never commanded."""
    world = World(short=-0.12, arrive=(0.0, 0.0, -0.3))
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == "NOT_ARRIVED", a.out
    ahead, across = pp._car_frame(world.car, BLOCK)
    assert ahead < 0.21 + 0.045 and abs(across) > 0.045, (ahead, across)  # beside the finger line, inside the tips
    assert world.timed_moves() == [] and not world.closed and not world.opened
    assert "finger" in a.out.error["message"]


@pytest.mark.parametrize("section", ["pick", "place"])
def test_the_elapsed_bound_counts_the_turns_and_every_move(tmp_path, fast, section):
    """The bad bound first: one that counts one move per drive and no turn is below what a weak car published (the
    attempt helper's check would refuse it); the real bound holds it."""
    weak = {"turn_eff": 0.5, "drive_eff": 0.5, "back_eff": 0.5}
    if section == "pick":
        root, skill = make_root(tmp_path), "pick_object"
        a = pick(root, World(arrive=(0.05, -0.04, 0.9), **weak))
    else:
        root, skill = place_root(tmp_path), "place_object"
        a = place(root, holding_world(**weak))
    assert a.out.status == "succeeded", a.out
    moves = sum(s["primitive"] == "timed_move" for p in a.plans for s in p["steps"])
    assert moves >= (5 if section == "pick" else 2)  # pick: a turn, two final moves, two back; place: two back
    env = env_of(root)
    assert a.seconds > pp.elapsed_bound(env, loops_cut(env.view(), section), skill)
    assert a.seconds <= pp.elapsed_bound(env, env.view(), skill)


def test_the_elapsed_bound_needs_the_skills_setup(tmp_path):
    env = env_of(make_root(tmp_path, floor=False))
    for skill in ("pick_object", "place_object"):
        assert pp.elapsed_bound(env, env.view(), skill) > 0  # the floor is per location: the bound needs none
    env = env_of(make_root(tmp_path / "bare", drop=("pick", "place")))
    with pytest.raises(base.StepFailure, match="pick"):
        pp.elapsed_bound(env, env.view(), "pick_object")
    with pytest.raises(base.StepFailure, match="place"):
        pp.elapsed_bound(env, env.view(), "place_object")


def test_the_pick_takes_the_side_with_a_path(root, fast):
    world = World(blocked_yaw_sign=1)  # nothing from the south
    a = pick(root, world)
    assert a.out.status == "succeeded", a.out
    navs = [t for cap, t in world.missions if cap == "nav_goal"]
    assert len(navs) == 1 and navs[0][2] < 0


def test_no_side_with_a_path_is_no_path_and_nothing_moves(root, fast):
    world = World(blocked_yaw_sign=1)
    world.blocked_yaw_sign = None
    world.mission = _blocked_everywhere(world)
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == "NO_PATH"
    assert not world.publishes and "nav_goal" not in [c for c, _ in world.missions]


def _blocked_everywhere(world):
    async def mission(steps, *, name=None, timeout_s=None, mission_id=None):
        (step,) = steps
        world.missions.append((step["capability"], None))
        reply = _no_path()
        return mission_id, dataclasses.replace(reply, steps=tuple({**s, "id": step["id"]} for s in reply.steps))
    return mission


def test_a_slipped_grasp_is_grasp_missed(root, fast):
    world = World(stuck=True)  # the close goes out, the jaws never move: the block stays on the floor
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == pp.GRASP_MISSED, a.out
    assert a.carried == [] and world.gripper() == [True, False]  # a close was sent: that is never "held"


@pytest.mark.parametrize("after", ["occluded", "blackout", "frozen", "silent"])
def test_a_camera_that_cannot_witness_the_grasp_is_uncertain(root, fast, after):
    world = World()
    a = pick(root, world, Peer(world, after=after))
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out
    assert a.carried == [] and world.holding is not None  # truth: held; the agent cannot show it, so it never says so


def test_a_tracker_that_cannot_witness_the_back_off_is_uncertain(root, fast):
    world = World(lost_after_close=True)
    a = pick(root, world)
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out
    assert a.carried == []


def test_a_car_that_did_not_back_off_is_uncertain_never_missed(root, fast):
    world = World(stuck=True, back_eff=0.0)  # not held and the car stays: a blob at the spot proves nothing
    a = pick(root, world)
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out


@pytest.mark.parametrize("blocks, code", [((), pp.OBJECT_NOT_PRESENT), ((BLOCK, (3.6, 2.6)), pp.AMBIGUOUS_OBJECT)])
def test_a_pick_locates_exactly_one_object_before_anything_moves(root, fast, blocks, code):
    world = World(blocks=blocks)
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == code
    assert not world.publishes and not world.missions


@pytest.mark.parametrize("before, code", [("blackout", "IMAGE_UNUSABLE"), ("silent", "SENSOR_STALE")])
def test_a_camera_out_before_the_pick_fails_with_nothing_moved(root, fast, before, code):
    world = World()
    a = pick(root, world, Peer(world, before=before))
    assert a.out.status == "failed" and error_code(a.out) == code
    assert not world.publishes and not world.missions


def test_a_pick_without_a_peer_session_fails_before_anything_moves(root, fast):
    world = World()
    a = attempt(root, "pick_object", {"object_id": OID}, world, None)
    assert a.out.status == "failed" and error_code(a.out) == "SERVICE_UNAVAILABLE"
    assert not world.publishes and not world.missions


def test_an_object_already_at_the_jaw_is_not_picked_again(root, fast):
    x, y, yaw = PLACE_POSE
    at_jaw = (x + JAW_C * math.cos(yaw), y + JAW_C * math.sin(yaw))
    world = World(blocks=(at_jaw,))
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == pp.GRASP_UNCONFIRMED
    assert not world.publishes and not world.missions


def test_a_pre_grasp_arrival_outside_the_tolerance_is_not_arrived_and_no_close(root, fast):
    world = World(arrive=(0.3, 0.0, 0.0))
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == "NOT_ARRIVED"
    assert world.gripper() == [] and not world.closed


def test_an_object_that_moved_before_the_final_approach_is_not_grasped(root, fast):
    world = World()
    peer = Peer(world)
    real = peer.snapshot

    async def snapshot(*, timeout_ms=10000):
        if sum(1 for c in peer.calls if c[0] == "snapshot") == 1:  # someone nudged the block during the drive
            world.blocks[0] = (BLOCK[0] + 0.2, BLOCK[1])
        return await real(timeout_ms=timeout_ms)
    peer.snapshot = snapshot
    a = pick(root, world, peer)
    assert a.out.status == "failed" and not world.closed, a.out


# ------------------------------------------------------------------ place_object


class MovingPeer(Peer):
    """camera_01 is moved (a new epoch) once the world's jaws moved: every frame after the effect is of a pose its
    area and floor were not taught in."""

    def __init__(self, world, root):
        super().__init__(world)
        self.root, self.moved = root, False

    async def snapshot(self, *, timeout_ms=10000):
        if (self.world.closed or self.world.opened) and not self.moved:
            self.moved = bool(move_source(self.root))
        return await super().snapshot(timeout_ms=timeout_ms)


def test_a_camera_moved_after_the_close_leaves_the_grasp_uncertain(root, fast):
    world = World()
    a = pick(root, world, MovingPeer(world, root))
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out
    assert "camera_moved" in a.out.error["message"]
    assert a.carried == [] and world.holding is not None  # truth: held; never claimed through a moved camera


def holding_world(**kw):
    """The car facing north at the release pose with the block between its jaws."""
    car = (BLOCK[0], BLOCK[1] - JAW_C, math.pi / 2)
    world = World(car=car, blocks=(BLOCK,), **kw)
    world.holding = (0, (JAW_C, 0.0))
    return world


def place_root(tmp_path):
    r = make_root(tmp_path, places=())
    store.write_entry(r, "laptop", "places", "pickup_zone", ROBOT,
                      place_entry(pose=(BLOCK[0], BLOCK[1] - JAW_C, math.pi / 2), epoch=EPOCH))
    return r


def test_a_place_that_lets_go_succeeds_and_reports_where_the_object_was_seen(tmp_path, fast):
    world = holding_world()
    a = place(place_root(tmp_path), world)
    assert a.out.status == "succeeded", a.out
    assert a.out.result == {"object_id": OID, "released": True, "location_id": "pickup_zone"}
    (seen,) = a.out.observations
    assert {k: seen[k] for k in ("kind", "entity_id", "location_id", "label")} == {
        "kind": "object_seen", "entity_id": OID, "location_id": "pickup_zone", "label": "red_block"}
    assert seen["attrs"]["placed_by"] == ROBOT
    assert np.allclose(seen["attrs"]["xy_m"], BLOCK, atol=0.05)
    assert a.carried == [None] and world.holding is None
    assert world.gripper() == [True] and world.timed_moves()[-1]["v"] < 0
    assert world.effect_at_close is None  # no close in a place


def test_an_open_that_did_not_let_go_is_release_unconfirmed(tmp_path, fast):
    world = holding_world(stuck=True)
    a = place(place_root(tmp_path), world)
    assert a.out.status == "uncertain" and error_code(a.out) == pp.RELEASE_UNCONFIRMED, a.out
    assert a.carried == [] and world.holding is not None  # still attached: never "released"


@pytest.mark.parametrize("after", ["occluded", "blackout", "frozen", "silent"])
def test_a_camera_that_cannot_witness_the_release_is_uncertain(tmp_path, fast, after):
    world = holding_world()
    a = place(place_root(tmp_path), world, Peer(world, after=after))
    assert a.out.status == "uncertain" and error_code(a.out) == pp.RELEASE_UNCONFIRMED, a.out
    assert a.carried == []


def test_a_camera_moved_after_the_open_leaves_the_release_uncertain(tmp_path, fast):
    r = place_root(tmp_path)
    world = holding_world()
    a = place(r, world, MovingPeer(world, r))
    assert a.out.status == "uncertain" and error_code(a.out) == pp.RELEASE_UNCONFIRMED, a.out
    assert pp.PLACE_UNVERIFIABLE in a.out.error["message"]
    assert a.carried == []


def test_a_place_away_from_the_taught_pose_is_wrong_location_and_nothing_opens(tmp_path, fast):
    world = holding_world()
    world._move_to((BLOCK[0] - 0.5, BLOCK[1] - JAW_C, math.pi / 2))
    a = place(place_root(tmp_path), world)
    assert a.out.status == "failed" and error_code(a.out) == pp.WRONG_LOCATION
    assert world.gripper() == [] and not world.timed_moves()


def test_a_place_with_a_lost_tracker_is_uncertain(tmp_path, fast):
    world = holding_world()
    world.lost_after_close = True
    world.closed = True  # the tracker is gone from the start of the release on
    a = place(place_root(tmp_path), world)
    assert a.out.status == "failed" and error_code(a.out) == "LOCALIZATION_INVALID"
    assert world.gripper() == []


# ------------------------------------------------------------------ a back-off the tracker dropped (gated run 8)


def _is_confirm(move, root):
    """move is the body's tracked confirm drive (navigate_to_tracked's numbers), backward."""
    nav = env_of(root).view().perception.navigate_to_tracked
    return math.isclose(move["v"], -nav.confirm_v_mps) and move["w"] == 0 and \
        math.isclose(move["duration_s"], nav.confirm_s)


def _after_jaws(world):
    """The timed moves published after the gripper's last close or open."""
    k = max(i for i, (t, _) in enumerate(world.publishes) if t == GRIPPER_TOPIC)
    return [json.loads(m["data"]) for t, m in world.publishes[k + 1:] if t == GUARD_TIMED_TOPIC]


def _last_failed(a):
    return [line for line in a.log if line["kind"] == "step_failed"][-1]


def test_a_pick_whose_back_off_the_tracker_dropped_confirms_again_and_holds(root, clock):
    world = World(drop="unconfirmed", clock=clock)
    a = pick(root, world)
    assert a.out.status == "succeeded", a.out
    assert a.out.result["held"] is True and a.carried == [OID] and world.holding is not None
    back = _after_jaws(world)
    assert all(m["v"] < 0 for m in back) and sum(_is_confirm(m, root) for m in back) == 1
    assert world.confirm_at is not None  # the confirm drive came after the dropped move was judged
    kinds = [line["kind"] for line in a.log]
    assert kinds.index("reconfirm") < kinds.index("confirm_ready") < kinds.index("confirmed")
    verdict = [line for line in a.log if line["kind"] == "verdict"][-1]
    assert verdict["verdict"] == pp.HELD


def test_a_place_whose_back_off_the_tracker_dropped_confirms_again_and_releases(tmp_path, clock):
    r = place_root(tmp_path)
    world = holding_world(drop="unconfirmed", clock=clock)
    a = place(r, world)
    assert a.out.status == "succeeded", a.out
    assert a.out.result["released"] is True and a.carried == [None] and world.holding is None
    assert sum(_is_confirm(m, r) for m in _after_jaws(world)) == 1


# the emulated car's backward share of a commanded move (gated runs 10 and 11: 0.12-0.14 m of 0.25 m), so the back-off's
# two moves command nearly all of TRAVEL_CAP x backoff_m
EMULATED_BACK_EFF = 0.52


def _check_confirm_on_top_of_the_cap(r, world, a, section):
    """The back-off's second move dropped with the travel cap all but spent: the confirm drive still ran, as the last
    move, though the moves and it command more than the cap (the old check refused it); the moves stay within it."""
    assert a.out.status == "succeeded", a.out
    back = _after_jaws(world)
    assert len(back) == 3 and _is_confirm(back[-1], r) and not any(_is_confirm(m, r) for m in back[:-1])
    env = env_of(r)
    view = env.view()
    nav, cap = view.perception.navigate_to_tracked, pp.TRAVEL_CAP * pp._policy(env, view, section).backoff_m
    moves = sum(abs(m["v"]) * m["duration_s"] for m in back[:-1])
    assert moves <= cap + 1e-9 < moves + nav.confirm_v_mps * nav.confirm_s
    assert world.confirm_at is not None


def test_a_pick_back_off_dropped_on_its_last_move_confirms_on_top_of_the_travel_cap(root, clock):
    world = World(drop="unconfirmed", drop_move=2, back_eff=EMULATED_BACK_EFF, clock=clock)
    a = pick(root, world)
    _check_confirm_on_top_of_the_cap(root, world, a, "pick")
    assert a.out.result["held"] is True and a.carried == [OID] and world.holding is not None


def test_a_place_back_off_dropped_on_its_last_move_confirms_on_top_of_the_travel_cap(tmp_path, clock):
    """Gated run 11's L3 (run 8's L1 the same): uncertain release_unconfirmed at loc_ok on e977cb9, the cap spent."""
    r = place_root(tmp_path)
    world = holding_world(drop="unconfirmed", drop_move=2, back_eff=EMULATED_BACK_EFF, clock=clock)
    a = place(r, world)
    _check_confirm_on_top_of_the_cap(r, world, a, "place")
    assert a.out.result["released"] is True and a.carried == [None] and world.holding is None


def test_a_slipped_grasp_whose_back_off_the_tracker_dropped_is_still_grasp_missed(root, clock):
    world = World(stuck=True, drop="unconfirmed", clock=clock)
    a = pick(root, world)
    assert a.out.status == "failed" and error_code(a.out) == pp.GRASP_MISSED, a.out
    assert a.carried == [] and sum(_is_confirm(m, root) for m in _after_jaws(world)) == 1


def test_a_confirm_drive_merged_into_the_dropped_move_never_confirms_and_is_uncertain(root, clock):
    world = World(drop="unconfirmed", judge_s=2.5, clock=clock)  # the localizer judges later than the skill waits
    a = pick(root, world)
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out
    back = _after_jaws(world)
    assert sum(_is_confirm(m, root) for m in back) == 1 and _is_confirm(back[-1], root)  # nothing moves after it
    assert world.holding is not None and a.carried == []  # truth: held; unconfirmed is never "held"
    assert _last_failed(a)["step"] == "confirmed"


@pytest.mark.parametrize("drop", ["lost", "ambiguous"])
def test_a_back_off_the_tracker_lost_or_cannot_tell_apart_sends_no_confirm_drive(root, clock, drop):
    world = World(drop=drop, clock=clock)
    a = pick(root, world)
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out
    assert not any(_is_confirm(m, root) for m in _after_jaws(world)) and a.carried == []
    assert _last_failed(a)["step"] == "confirm_ready"


@pytest.mark.parametrize("guard, code", [("estop", base.LOCALIZATION_INVALID), ("override", base.MANUAL_OVERRIDE)])
def test_a_guard_that_is_not_idle_gets_no_confirm_drive(root, clock, guard, code):
    world = World(drop="unconfirmed", guard=guard, clock=clock)
    a = pick(root, world)
    assert a.out.status == "uncertain" and error_code(a.out) == pp.GRASP_UNCONFIRMED, a.out
    assert not any(_is_confirm(m, root) for m in _after_jaws(world))
    failed = _last_failed(a)
    assert failed["step"] == "confirm_ready" and failed["code"] == code


@pytest.mark.parametrize("skill, section", [("pick_object", "pick"), ("place_object", "place")])
def test_the_elapsed_bound_counts_the_confirm_drive_of_a_tracked_body(root, skill, section):
    """The bound without the confirm plan (a view without navigate_to_tracked: no confirm drive) is the bound of
    the tracked body less exactly one confirm plan."""
    env = env_of(root)
    view = env.view()
    untracked = dataclasses.replace(view, perception=view.perception.model_copy(update={"navigate_to_tracked": None}))
    setup = (pp.PickObject() if section == "pick" else pp.PlaceObject()).setup(env)
    extra = base.plan_seconds(pp.confirm_steps(env, view, setup, getattr(view.perception, section)))
    assert extra > 0
    assert pp.elapsed_bound(env, view, skill) == pytest.approx(pp.elapsed_bound(env, untracked, skill) + extra)
