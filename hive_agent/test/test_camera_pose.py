"""A13 METHOD 1: the camera pose epoch (skills/camera_pose.py). Refusals first: an unknown, malformed or other
epoch holds for nothing; inspect_area / capture_image refuse camera_moved at precheck, in the fleet report and at
plan time, and the floor gives no arena xy across epochs. Then what starts an epoch (a non-zero timed_move or a
nav_goal of a body with a camera, before it is sent) and what does not (the stop, a zero move, a body without a
camera). Real laptop bodies and perception, a temp arena with teach entries made here."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pydantic
import pytest

from hive_agent.body import load_body
from hive_agent.core.health import HealthView
from hive_agent.skills import base, camera_pose, registry
from hive_agent.teach import model, store
from teach_builders import CAMERA_EPOCH, FLOOR_XY, area_entry, floor_entry, floor_project, set_camera_epoch
from test_skills import FakeCar, frame, run

REPO = Path(__file__).resolve().parents[2]
CAMERA, LIDAR = "camera_01", "lidar_01"
W, H = 320, 240
WORK = ((0, 100), (319, 100), (319, 239), (0, 239))
PICKUP = ((150, 100), (319, 100), (319, 170), (150, 170))
OTHER = "20261202T130000Z-0f0f0f"
SMALL = {"f": 233.0, "c": (159.5, 119.5)}
INSPECT = {"area_id": "work_area", "object_query": {"label": "red_block"}}


def env_of(root, robot=CAMERA):
    return base.SkillEnv(robot_id=robot, body=load_body(REPO / "robots", robot, "laptop"), profile="laptop",
                         root=root)


def write_areas(root, **extra):
    topic = env_of(root).sensor("camera")[1]
    for aid, poly in (("work_area", WORK), ("pickup_zone", PICKUP)):
        store.write_entry(root, "laptop", "areas", aid, CAMERA, area_entry(polygon=poly, topic=topic, **extra))


@pytest.fixture
def bare(tmp_path):
    """The laptop perception, nothing taught, no camera pose file."""
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    (r / "arena" / "arena.laptop.yaml").write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    return r


@pytest.fixture
def root(bare):
    """Both areas taught in CAMERA_EPOCH, the camera standing in it."""
    write_areas(bare)
    set_camera_epoch(bare, CAMERA)
    return bare


def health(*fresh):
    return HealthView((), "idle", frozenset(fresh))


def precheck(root, skill, params):
    return registry.table(env_of(root))[skill][2](params, health("camera"))


def code_of(problem):
    return None if problem is None else problem[0]


# ------------------------------------------------------------------ the epoch file: unknown holds for nothing


def test_no_file_is_an_unknown_epoch(tmp_path):
    assert camera_pose.read(tmp_path, "laptop", CAMERA) is None


@pytest.mark.parametrize("text", ["", "not json", "[]", '{"epoch": 3}', '{"epoch": "20261202T1200Z-abc123"}',
                                  '{"epoch": "20261202T120000Z-ABC123"}', '{"set_at": "x"}'])
def test_an_unreadable_or_malformed_file_is_an_unknown_epoch(tmp_path, text):
    path = camera_pose.path_of(tmp_path, "laptop", CAMERA)
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    assert camera_pose.read(tmp_path, "laptop", CAMERA) is None


def test_an_unknown_or_missing_epoch_never_holds():
    assert not camera_pose.holds(None, CAMERA_EPOCH)
    assert not camera_pose.holds(CAMERA_EPOCH, None)
    assert not camera_pose.holds(None, None)
    assert not camera_pose.holds(OTHER, CAMERA_EPOCH)
    assert camera_pose.holds(CAMERA_EPOCH, CAMERA_EPOCH)


def test_restore_refuses_anything_but_a_token(tmp_path):
    for bad in ("", "3", "20261202T120000Z", None, 3):
        with pytest.raises(ValueError):
            camera_pose.restore(tmp_path, "laptop", CAMERA, bad, "test")
    assert camera_pose.read(tmp_path, "laptop", CAMERA) is None


def test_bump_starts_a_new_epoch_per_profile_and_robot(tmp_path):
    first = camera_pose.bump(tmp_path, "laptop", CAMERA, "test")
    assert camera_pose.is_token(first) and camera_pose.read(tmp_path, "laptop", CAMERA) == first
    second = camera_pose.bump(tmp_path, "laptop", CAMERA, "test")
    assert second != first and camera_pose.read(tmp_path, "laptop", CAMERA) == second
    assert camera_pose.read(tmp_path, "desktop", CAMERA) is None
    assert camera_pose.read(tmp_path, "laptop", "sim_amr_01") is None
    doc = json.loads(camera_pose.path_of(tmp_path, "laptop", CAMERA).read_text(encoding="utf-8"))
    assert doc["epoch"] == second and doc["why"] == "test" and doc["set_at"]
    assert [p.name for p in camera_pose.path_of(tmp_path, "laptop", CAMERA).parent.iterdir()] == [f"{CAMERA}.json"]


def test_current_or_new_keeps_a_known_epoch_and_creates_one_otherwise(tmp_path):
    made = camera_pose.current_or_new(tmp_path, "laptop", CAMERA)
    assert camera_pose.is_token(made)
    assert camera_pose.current_or_new(tmp_path, "laptop", CAMERA) == made


def test_restore_sets_the_given_epoch(tmp_path):
    camera_pose.bump(tmp_path, "laptop", CAMERA, "moved")
    assert camera_pose.restore(tmp_path, "laptop", CAMERA, OTHER, "camera-home PASS") == OTHER
    assert camera_pose.read(tmp_path, "laptop", CAMERA) == OTHER


# ------------------------------------------------------------------ the teach model carries the epoch


@pytest.mark.parametrize("bad", ["", "3", "20261202T120000Z", "20261202T120000Z-abc12", 3])
def test_a_malformed_camera_epoch_is_refused(bad):
    with pytest.raises(pydantic.ValidationError):
        model.AreaTeach.model_validate(area_entry(camera_epoch=bad))
    with pytest.raises(pydantic.ValidationError):
        model.FloorTeach.model_validate(floor_entry(camera_epoch=bad))


def test_an_entry_without_camera_epoch_is_valid_and_holds_none():
    legacy = area_entry()
    legacy.pop("camera_epoch")
    assert model.AreaTeach.model_validate(legacy).camera_epoch is None
    assert model.AreaTeach.model_validate(area_entry()).camera_epoch == CAMERA_EPOCH


# ------------------------------------------------------------------ camera_moved: refusals


@pytest.mark.parametrize("skill, params", [("inspect_area", INSPECT), ("capture_image", {"area_id": "work_area"})])
def test_the_camera_skills_refuse_an_area_of_another_epoch(root, skill, params):
    camera_pose.bump(root / "runs", "laptop", CAMERA, "moved")
    code, message = precheck(root, skill, params)
    assert code == "camera_moved" and "camera-home" in message


@pytest.mark.parametrize("skill, params", [("inspect_area", INSPECT), ("capture_image", {"area_id": "work_area"})])
def test_the_camera_skills_refuse_an_area_taught_before_epochs(bare, skill, params):
    write_areas(bare, camera_epoch=None)
    entry = store.load_view(bare, "laptop").teach.area("work_area", CAMERA)
    assert entry.camera_epoch is None
    set_camera_epoch(bare, CAMERA)
    code, message = precheck(bare, skill, params)
    assert code == "camera_moved" and "teach it again" in message


@pytest.mark.parametrize("skill, params", [("inspect_area", INSPECT), ("capture_image", {"area_id": "work_area"})])
def test_the_camera_skills_refuse_when_the_epoch_is_unknown(bare, skill, params):
    write_areas(bare)
    code, message = precheck(bare, skill, params)
    assert code == "camera_moved" and "unknown" in message


def test_an_untaught_area_is_still_area_not_taught_first(root):
    camera_pose.bump(root / "runs", "laptop", CAMERA, "moved")
    assert code_of(precheck(root, "capture_image", {"area_id": "dropoff_zone"})) == "AREA_NOT_TAUGHT"


def test_the_report_shows_camera_moved_and_still_lists_the_areas(root):
    env = env_of(root)
    camera_pose.bump(root / "runs", "laptop", CAMERA, "moved")
    for name in ("inspect_area", "capture_image"):
        problem, lists = registry.SKILLS[name].report(env, health("camera"))
        assert code_of(problem) == "camera_moved", name
        assert lists == {"areas": ["pickup_zone", "work_area"]}


def test_one_area_of_the_current_epoch_makes_the_report_ready(root):
    env = env_of(root)
    camera_pose.bump(root / "runs", "laptop", CAMERA, "moved")
    topic = env.sensor("camera")[1]
    store.write_entry(root, "laptop", "areas", "pickup_zone", CAMERA,
                      area_entry(polygon=PICKUP, topic=topic,
                                 camera_epoch=camera_pose.read(root / "runs", "laptop", CAMERA)))
    assert registry.SKILLS["inspect_area"].report(env, health("camera"))[0] is None
    assert code_of(precheck(root, "inspect_area", INSPECT)) == "camera_moved"   # work_area is still another epoch
    params = {"area_id": "pickup_zone", "object_query": {"label": "red_block"}}
    assert precheck(root, "inspect_area", params) is None


def test_a_robot_with_no_areas_is_not_camera_moved_in_the_report(bare):
    problem, lists = registry.SKILLS["capture_image"].report(env_of(bare), health("camera"))
    assert problem is None and lists == {"areas": []}


def test_the_epoch_changing_after_acceptance_fails_the_attempt_before_the_snapshot(root):
    assert precheck(root, "inspect_area", INSPECT) is None
    camera_pose.bump(root / "runs", "laptop", CAMERA, "moved")
    car = FakeCar(image=frame(red_at=(200, 120)))
    out, plans, _ = run(env_of(root), "inspect_area", INSPECT, car)
    assert out.status == "failed" and out.error["code"] == "camera_moved"
    assert plans == [] and not [c for c in car.calls if c[0] == "snapshot"]


def test_the_matching_epoch_passes(root):
    assert precheck(root, "inspect_area", INSPECT) is None
    assert precheck(root, "capture_image", {"area_id": "work_area"}) is None


# ------------------------------------------------------------------ the floor: no arena xy across epochs


def write_floor(root, **extra):
    topic = env_of(root).sensor("camera")[1]
    entry = floor_entry(px=[floor_project(x, y, **SMALL) for x, y in FLOOR_XY], topic=topic,
                        image={"width": W, "height": H, "path": "runs/teach/laptop/camera_01/floor_x.png",
                               "sha256": "d" * 64})
    entry.update(extra)
    store.write_floor(root, "laptop", CAMERA, entry)


@pytest.mark.parametrize("floor_epoch, words", [(OTHER, "camera pose epoch"), (None, "before camera pose epochs")])
def test_a_floor_of_another_epoch_gives_no_xy(root, floor_epoch, words):
    write_floor(root, camera_epoch=floor_epoch)
    out, _, log = run(env_of(root), "inspect_area", INSPECT, FakeCar(image=frame(red_at=(200, 120))))
    assert out.status == "succeeded"
    assert "xy_m" not in out.observations[0]["attrs"]
    detect = next(line for line in log if line["kind"] == "detect")
    assert words in detect["floor"] and "no xy_m" in detect["floor"]


def test_a_floor_of_the_current_epoch_gives_xy(root):
    write_floor(root)
    out, _, _ = run(env_of(root), "inspect_area", INSPECT, FakeCar(image=frame(red_at=(200, 120))))
    assert "xy_m" in out.observations[0]["attrs"]


# ------------------------------------------------------------------ what starts an epoch


class MoveCar:
    """A car that records publishes, estops and missions with the camera epoch current when each was sent."""

    def __init__(self, runs_dir, robot):
        self.runs_dir, self.robot, self.sent = runs_dir, robot, []

    def _epoch(self):
        return camera_pose.read(self.runs_dir, "laptop", self.robot)

    async def publish(self, topic, mtype, msg):
        self.sent.append(("publish", topic, self._epoch()))
        return True

    async def estop(self):
        self.sent.append(("estop", None, self._epoch()))
        return True


@pytest.fixture
def fast(monkeypatch):
    real = asyncio.sleep

    async def instant(seconds, *args, **kwargs):
        await real(0)

    monkeypatch.setattr(asyncio, "sleep", instant)


def primitive(root, robot, name, args, car):
    env = env_of(root, robot)
    log = base.AttemptLog(root / "runs" / "run-test" / "a.jsonl")
    ctx = SimpleNamespace(next_seq=lambda: 1, set_location=lambda location: None)
    run_ = base.Run(env, {}, "a", "run-test", None, log, base.RecordingClient(car, log), ctx=ctx)
    step = SimpleNamespace(id="s1", primitive=name, args=args)
    value = asyncio.run(base.run_primitive(run_, step))
    lines = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    return value, lines


def test_a_zero_move_does_not_start_an_epoch(root, fast):
    car = MoveCar(root / "runs", CAMERA)
    primitive(root, CAMERA, "timed_move", {"v": 0.0, "w": 0.0, "duration_s": 0.2}, car)
    assert camera_pose.read(root / "runs", "laptop", CAMERA) == CAMERA_EPOCH
    assert car.sent == [("publish", "/hive/cmd_vel_timed", CAMERA_EPOCH)]


def test_the_stop_is_an_estop_and_does_not_start_an_epoch(root, fast):
    car = MoveCar(root / "runs", CAMERA)
    value, lines = primitive(root, CAMERA, "stop", {}, car)
    assert value is True and car.sent == [("estop", None, CAMERA_EPOCH)]
    assert camera_pose.read(root / "runs", "laptop", CAMERA) == CAMERA_EPOCH
    assert [line["tool"] for line in lines if line["kind"] == "mcp"] == ["ros2_estop"]


def test_a_body_without_a_camera_starts_no_epoch(bare, fast):
    car = MoveCar(bare / "runs", LIDAR)
    primitive(bare, LIDAR, "timed_move", {"v": 0.15, "w": 0.0, "duration_s": 0.2}, car)
    assert not (bare / "runs" / "camera_pose").exists()


@pytest.mark.parametrize("v, w", [(0.15, 0.0), (0.0, -1.4764), (-0.15, 0.5)])
def test_a_move_of_a_camera_body_starts_an_epoch_before_it_is_sent(root, fast, v, w):
    car = MoveCar(root / "runs", CAMERA)
    _, lines = primitive(root, CAMERA, "timed_move", {"v": v, "w": w, "duration_s": 0.2}, car)
    new = camera_pose.read(root / "runs", "laptop", CAMERA)
    assert new not in (None, CAMERA_EPOCH)
    assert car.sent == [("publish", "/hive/cmd_vel_timed", new)]   # already the new epoch when sent
    bump = [line for line in lines if line["kind"] == "camera_epoch"]
    assert len(bump) == 1 and bump[0]["epoch"] == new and bump[0]["previous"] == CAMERA_EPOCH


def test_a_move_whose_publish_fails_still_started_an_epoch(root, fast):
    class Down(MoveCar):
        async def publish(self, topic, mtype, msg):
            raise RuntimeError("server gone")

    with pytest.raises(base.StepFailure):
        primitive(root, CAMERA, "timed_move", {"v": 0.15, "w": 0.0, "duration_s": 0.2}, Down(root / "runs", CAMERA))
    assert camera_pose.read(root / "runs", "laptop", CAMERA) not in (None, CAMERA_EPOCH)


def test_a_nav_goal_of_a_camera_body_starts_an_epoch(tmp_path, fast):
    from hive_agent.act.agenticros import MissionResult
    robot = "sim_amr_01"
    set_camera_epoch(tmp_path, robot)
    seen = []

    class Nav:
        async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
            seen.append(camera_pose.read(tmp_path / "runs", "laptop", robot))
            step = {"id": "s1", "status": "ok", "outputs": {"goal_status": 4, "success": True}}
            return mission_id, MissionResult("ok", "", (step,), {})

    value, _ = primitive(tmp_path, robot, "nav_goal", {"x": 1.0, "y": 1.0, "yaw": 0.0, "timeout_ms": 1000}, Nav())
    assert value["goal_status"] == 4
    assert seen and seen[0] not in (None, CAMERA_EPOCH)
