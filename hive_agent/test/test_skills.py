"""scan_route, capture_image and inspect_area through run_skill, with a fake car, the real laptop bodies and a temp
arena (the real perception section + teach entries made for the synthetic data). Prechecks, the published and
logged step plans, the exact fake_world result/observation keys, and the SENSOR_STALE recovery with the LLM client
(fake transport) and with its deterministic fallback."""
import asyncio
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hive_agent.act.agenticros import COMMAND_EXPIRED, SERVICE_UNAVAILABLE, AgenticRosError
from hive_agent.body import load_body
from hive_agent.core.health import HealthView
from hive_agent.core.skills import SkillContext
from hive_agent.llm import client as llm
from hive_agent.skills import base, registry
from hive_agent.skills import step_plan as sp
from hive_agent.teach import store
from teach_builders import FLOOR_XY, area_entry, floor_entry, floor_project, route_entry, set_camera_epoch

REPO = Path(__file__).resolve().parents[2]
LIDAR, CAMERA = "lidar_01", "camera_01"
N = 360
BEAMS = tuple(range(20, 40))
W, H = 320, 240
WORK = ((0, 100), (319, 100), (319, 239), (0, 239))
PICKUP = ((150, 100), (319, 100), (319, 170), (150, 170))


def scan_msg(k, closer=None):
    ranges = [1.5] * N
    for i, v in (closer or {}).items():
        ranges[i] = v
    return {"header": {"stamp": {"sec": 100 + k, "nanosec": 0}, "frame_id": "laser"}, "angle_min": -math.pi,
            "angle_max": math.pi, "angle_increment": 2 * math.pi / N, "range_min": 0.15, "range_max": 12.0,
            "ranges": ranges}


def frame(red_at=None, flat=False):
    rng = np.random.default_rng(7)
    img = np.full((H, W, 3), 120, np.uint8) if flat else rng.integers(90, 160, (H, W, 3), dtype=np.uint8)
    if red_at:
        x, y = red_at
        img[y:y + 14, x:x + 14] = (35, 30, 215)
    return cv2.imencode(".png", img)[1].tobytes()


STALE = AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once", "Timeout waiting for message on /scan")


class FakeCar:
    def __init__(self, reads=None, image=None, fail_reads=0, error=STALE):
        self.reads = list(reads) if reads is not None else [scan_msg(k) for k in range(40)]
        self.image, self.fail_reads, self.error = image or frame(), fail_reads, error
        self.calls = []

    async def read(self, topic, mtype, timeout_ms):
        self.calls.append(("read", topic, timeout_ms))
        if self.fail_reads:
            self.fail_reads -= 1
            raise self.error
        if topic != "/scan":
            msg = {"data": "x"}
        else:  # the last message stays the latest, like a topic that stopped publishing
            msg = self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]
        return SimpleNamespace(message=msg, truncated=topic != "/scan")

    async def snapshot(self, *, timeout_ms=10000):
        self.calls.append(("snapshot", timeout_ms))
        return SimpleNamespace(data=self.image, width=W, height=H, mime_type="image/png", topic="/camera/raw")


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    (r / "arena" / "arena.laptop.yaml").write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    geom = {"angle_min_rad": -math.pi, "angle_increment_rad": 2 * math.pi / N, "beams": N}
    store.write_entry(r, "laptop", "routes", "pickup_corridor", LIDAR,
                      route_entry(beams=BEAMS, baseline=[1.5] * len(BEAMS), scan=geom, distance_m=[0.5, 2.0]))
    topic = env_of(r, CAMERA).sensor("camera")[1]
    for aid, poly in (("work_area", WORK), ("pickup_zone", PICKUP)):
        store.write_entry(r, "laptop", "areas", aid, CAMERA, area_entry(polygon=poly, topic=topic))
    set_camera_epoch(r, CAMERA)   # the camera stands where its areas were taught (A13)
    return r


def env_of(root, robot, config=None, transport=None):
    body = load_body(REPO / "robots", robot, "laptop")
    return base.SkillEnv(robot_id=robot, body=body, profile="laptop", root=root, llm_config=config,
                         llm_transport=transport)


def run(env, skill, params, car, attempt="1.t1.a1-test"):
    plans, progress = [], []
    ctx = SkillContext(progress.append, car, attempt_id=attempt, run_id="run-test", publish_plan=plans.append,
                       health=lambda: {"problems": []})
    out = asyncio.run(registry.table(env)[skill][1](ctx, params))
    log = [json.loads(line) for line in
           (env.runs_dir / "run-test" / f"{attempt}.jsonl").read_text(encoding="utf-8").splitlines()]
    return out, plans, log


def health(*fresh):
    return HealthView((), "idle", frozenset(fresh))


# ------------------------------------------------------------------ prechecks (refusals first)


@pytest.mark.parametrize("robot, skill, params, fresh, code", [
    (LIDAR, "scan_route", {"route_id": "back_corridor"}, ("lidar",), "ROUTE_NOT_TAUGHT"),
    (LIDAR, "scan_route", {"route_id": "pickup_corridor"}, (), "SENSOR_STALE"),
    (CAMERA, "capture_image", {"area_id": "dropoff_zone"}, ("camera",), "AREA_NOT_TAUGHT"),
    (CAMERA, "inspect_area", {"area_id": "work_area", "object_query": {"label": "yellow_duck"}}, ("camera",),
     "not_observable"),
    (CAMERA, "inspect_area", {"area_id": "work_area", "object_query": {"label": "red_block"}}, (), "SENSOR_STALE"),
])
def test_precheck_rejects(root, robot, skill, params, fresh, code):
    pre = registry.table(env_of(root, robot))[skill][2]
    assert pre(params, health(*fresh))[0] == code


def test_precheck_without_perception_is_not_ready(root):
    path = root / "arena" / "arena.laptop.yaml"
    path.write_text(path.read_text(encoding="utf-8").split("perception:")[0], encoding="utf-8")
    pre = registry.table(env_of(root, LIDAR))["scan_route"][2]
    assert pre({"route_id": "pickup_corridor"}, health("lidar"))[0] == "not_ready"


def test_desktop_body_without_a_measured_rate_is_not_ready(root, tmp_path):
    # the desktop body loads (rate_hz is no requirement) but has no freshness bound: never a default number.
    # B1: the real car's rate is observed (robots/<id>.measured.yaml); without that overlay it is unknown.
    robots = tmp_path / "robots_without_observed"
    shutil.copytree(REPO / "robots", robots)
    (robots / f"{LIDAR}.measured.yaml").unlink()
    assert load_body(REPO / "robots", LIDAR, "desktop").facts["lidar.rate_hz"].evidence_class == "observed"
    body = load_body(robots, LIDAR, "desktop")
    env = base.SkillEnv(robot_id=LIDAR, body=body, profile="laptop", root=root)
    code, message = registry.table(env)["scan_route"][2]({"route_id": "pickup_corridor"}, health("lidar"))
    assert code == "not_ready" and "rate_hz (unknown)" in message


def test_precheck_passes_when_taught_and_fresh(root):
    assert registry.table(env_of(root, LIDAR))["scan_route"][2]({"route_id": "pickup_corridor"}, health("lidar")) \
        is None
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    assert registry.table(env_of(root, CAMERA))["inspect_area"][2](params, health("camera")) is None


@pytest.mark.parametrize("skill, params", [
    ("scan_route", {}), ("scan_route", {"route_id": "x", "speed": 1}), ("scan_route", {"route_id": 3}),
    ("capture_image", {"area_id": "Work Area"}), ("inspect_area", {"area_id": "work_area"}),
    ("inspect_area", {"area_id": "work_area", "object_query": {"label": "red_block", "n": 2}}),
])
def test_params_are_exact(skill, params):
    assert registry.SKILLS[skill].params_problem(params)


def test_the_table_serves_only_the_bodys_skills(root):
    assert set(registry.table(env_of(root, LIDAR))) == {"scan_route", "navigate_to", "map_area"}
    assert set(registry.table(env_of(root, CAMERA))) == {"capture_image", "inspect_area", "search_object",
                                                         "approach_object", "find_object", "pursue_goal"}  # B4


# ------------------------------------------------------------------ scan_route


def test_scan_route_clear(root):
    env = env_of(root, LIDAR)
    out, plans, log = run(env, "scan_route", {"route_id": "pickup_corridor"}, FakeCar())
    assert out.status == "succeeded" and out.result == {"route_id": "pickup_corridor", "status": "clear"}
    assert out.observations == [{"kind": "route_clear", "entity_id": "pickup_corridor", "route_id": "pickup_corridor"}]
    assert len(plans) == 1
    plan = sp.StepPlan.model_validate(plans[0])
    assert [s.primitive for s in plan.steps] == ["check_fresh"] + ["read"] * 5 + ["classify", "report"]
    assert plan.planner == "template" and plan.commit_point == "report" and sp.plan_problems(plan, env.body) == []
    assert plan.steps[0].args["timeout_ms"] == math.ceil(5 / 7.2 * 1000)
    kinds = [line["kind"] for line in log]
    assert kinds.count("mcp") == 6 and "plan" in kinds and kinds[-1] == "outcome"


def test_scan_route_blocked(root):
    closer = {i: 1.0 for i in (25, 26, 27, 28)}
    reads = [scan_msg(k, closer) for k in range(40)]
    out, _, _ = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"}, FakeCar(reads))
    assert out.result == {"route_id": "pickup_corridor", "status": "blocked"}
    assert out.observations[0]["kind"] == "route_blocked"


def test_scan_route_reads_past_a_repeated_latest_message(root):
    # AgenticROS returns the topic's latest message: reads within one period repeat it. Each read step must wait
    # for a newer stamp, so a healthy lidar is never called stale.
    reads = [scan_msg(k // 3) for k in range(60)]
    out, plans, log = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"}, FakeCar(reads))
    assert out.status == "succeeded" and out.result["status"] == "clear" and len(plans) == 1
    classify = next(line for line in log if line["kind"] == "classify")
    assert [line["kind"] for line in log].count("mcp") > 6, classify


def test_scan_route_blind_in_the_region_is_stale_never_clear(root):
    # new messages, but no return in the taught region (a covered or failing lidar): the classifier says unknown
    reads = [scan_msg(k, {i: None for i in BEAMS}) for k in range(40)]
    out, plans, log = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"}, FakeCar(reads))
    assert out.status == "failed" and out.error["code"] == "SENSOR_STALE"
    assert "no data" in out.error["message"] and out.observations == []


def test_scan_route_repeated_stamps_are_stale_never_clear(root):
    out, plans, log = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"},
                          FakeCar([scan_msg(0)] * 40))
    assert out.status == "failed" and out.error["code"] == "SENSOR_STALE"
    assert "no message newer than stamp" in out.error["message"]
    assert out.observations == [] and len(plans) == 2  # template, then the fallback reread


def stale_reply(option, rationale="r"):
    return {"model": "test-model", "choices": [{"message": {"content": json.dumps(
        {"option_id": option, "rationale": rationale})}}], "usage": {"prompt_tokens": 9, "completion_tokens": 3}}


CFG = llm.LlmConfig("http://127.0.0.1:9/v1", "test-model", "sk-test-key")


def test_stale_scan_llm_chooses_reread_then_fails_honestly(root):
    seen = []

    def transport(cfg, path, body, timeout):
        seen.append(body)
        return stale_reply("reread_after_1s", "the lidar may have stalled briefly")

    env = env_of(root, LIDAR, CFG, transport)
    out, plans, log = run(env, "scan_route", {"route_id": "pickup_corridor"}, FakeCar(fail_reads=99))
    assert out.status == "failed" and out.error["code"] == "SENSOR_STALE"
    assert out.result["recovery"] == {"failure": "SENSOR_STALE", "options": ["reread_after_1s", "report_failed"],
                                      "chosen": "reread_after_1s", "source": "llm"}
    assert [p["planner"] for p in plans] == ["template", "llm"]
    assert "the lidar may have stalled briefly" in plans[1]["rationale"]
    kinds = [line["kind"] for line in log]
    assert kinds.count("options") == 1 and kinds.count("llm_call") == 1 and kinds.count("choice") == 1
    llm_line = next(line for line in log if line["kind"] == "llm_call")
    assert llm_line["model"] == "test-model" and llm_line["usage"]["prompt_tokens"] == 9
    context = json.loads(seen[0]["messages"][1]["content"])["context"]
    assert set(context) == {"self_model", "health", "failure", "knowledge"}
    assert "sk-test-key" not in json.dumps(log)


def test_stale_scan_without_llm_takes_the_fallback_with_the_same_result(root):
    out, plans, log = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"}, FakeCar(fail_reads=99))
    assert out.status == "failed" and out.error["code"] == "SENSOR_STALE"
    assert out.result["recovery"]["source"] == "fallback" and out.result["recovery"]["chosen"] == "reread_after_1s"
    assert [p["planner"] for p in plans] == ["template", "template"]
    choice = next(line for line in log if line["kind"] == "choice")
    assert choice["source"] == "fallback" and "not configured" in choice["errors"][0]


def test_llm_report_failed_ends_at_once(root):
    env = env_of(root, LIDAR, CFG, lambda *a: stale_reply("report_failed"))
    out, plans, _ = run(env, "scan_route", {"route_id": "pickup_corridor"}, FakeCar(fail_reads=99))
    assert out.error["code"] == "SENSOR_STALE" and out.result["recovery"]["chosen"] == "report_failed"
    assert len(plans) == 1


def test_llm_option_we_did_not_generate_is_never_taken(root):
    env = env_of(root, LIDAR, CFG, lambda *a: stale_reply("drive_forward"))
    out, plans, log = run(env, "scan_route", {"route_id": "pickup_corridor"}, FakeCar(fail_reads=99))
    assert out.result["recovery"]["chosen"] == "reread_after_1s" and out.result["recovery"]["source"] == "fallback"


def test_a_transient_stall_recovers(root):
    out, plans, _ = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"}, FakeCar(fail_reads=1))
    assert out.status == "succeeded" and out.result["status"] == "clear" and len(plans) == 2


def test_service_unavailable_is_not_retried(root):
    err = AgenticRosError(SERVICE_UNAVAILABLE, "ros2_subscribe_once", "the server is not running")
    out, plans, _ = run(env_of(root, LIDAR), "scan_route", {"route_id": "pickup_corridor"},
                        FakeCar(fail_reads=99, error=err))
    assert out.error["code"] == "SERVICE_UNAVAILABLE" and len(plans) == 1


# ------------------------------------------------------------------ camera skills


def test_capture_image_saves_the_png(root):
    env = env_of(root, CAMERA)
    out, plans, _ = run(env, "capture_image", {"area_id": "work_area"}, FakeCar(image=frame()))
    path = env.runs_dir / "run-test" / "images" / "1.t1.a1-test.png"
    assert out.status == "succeeded" and out.result == {"image_ref": path.resolve().as_uri()}
    assert out.observations == [{"kind": "image", "entity_id": "image:work_area", "area_id": "work_area",
                                 "attrs": {"image_ref": path.resolve().as_uri()}}]
    assert path.read_bytes() == frame()
    assert [s["primitive"] for s in plans[0]["steps"]] == ["check_fresh", "snapshot", "store_image", "report"]


def test_a_flat_frame_is_unusable(root):
    out, _, _ = run(env_of(root, CAMERA), "capture_image", {"area_id": "work_area"}, FakeCar(image=frame(flat=True)))
    assert out.status == "failed" and out.error["code"] == "IMAGE_UNUSABLE"


def test_inspect_area_finds_the_red_block_in_the_pickup_zone(root):
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, plans, _ = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(red_at=(200, 120))))
    assert out.status == "succeeded" and out.result == {"found": ["red_block_1"]}
    obs = out.observations[0]
    assert {k: obs[k] for k in ("kind", "entity_id", "area_id", "label", "location_id")} == {
        "kind": "object_seen", "entity_id": "red_block_1", "area_id": "work_area", "label": "red_block",
        "location_id": "pickup_zone"}
    assert set(obs["attrs"]) == {"profile", "confidence", "centroid_px", "area_px"}
    assert obs["attrs"]["profile"] == "red_block" and obs["attrs"]["area_px"] == pytest.approx(196, rel=0.1)
    assert [s["primitive"] for s in plans[0]["steps"]][-2:] == ["detect", "report"]


def test_inspect_area_two_blocks_left_to_right_and_location_by_floor_contact(root):
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    car = FakeCar(image=frame(red_at=(250, 120)))
    rng = np.random.default_rng(7)
    img = rng.integers(90, 160, (H, W, 3), dtype=np.uint8)
    img[120:134, 250:264] = (35, 30, 215)   # in the pickup zone polygon
    img[200:214, 40:54] = (35, 30, 215)     # in the work area only
    car.image = cv2.imencode(".png", img)[1].tobytes()
    out, _, _ = run(env_of(root, CAMERA), "inspect_area", params, car)
    assert out.result == {"found": ["red_block_1", "red_block_2"]}
    assert [o["location_id"] for o in out.observations] == ["work_area", "pickup_zone"]


def test_location_is_where_the_blob_meets_the_floor_not_its_centroid(root):
    # rows 160-173: the centroid (166.5) lies in the pickup polygon (rows 100-170), the floor contact (173) below it
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, _, _ = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(red_at=(200, 160))))
    obs = out.observations[0]
    assert obs["attrs"]["centroid_px"][1] < 170 and obs["location_id"] == "work_area"


# ------------------------------------------------------------------ floor point (A11)

SMALL = {"f": 233.0, "c": (159.5, 119.5)}   # floor_project's camera at this test's 320x240
BASE_ATTRS = {"profile", "confidence", "centroid_px", "area_px"}


def write_floor(root, **extra):
    topic = env_of(root, CAMERA).sensor("camera")[1]
    entry = floor_entry(px=[floor_project(x, y, **SMALL) for x, y in FLOOR_XY], topic=topic,
                        image={"width": W, "height": H, "path": "runs/teach/laptop/camera_01/floor_x.png",
                               "sha256": "d" * 64})
    entry.update(extra)
    store.write_floor(root, "laptop", CAMERA, entry)


def test_inspect_area_adds_the_floor_point_through_a_floor_teach(root):
    write_floor(root)
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, _, log = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(red_at=(200, 120))))
    obs = out.observations[0]
    assert {k: obs[k] for k in ("kind", "entity_id", "area_id", "label", "location_id")} == {
        "kind": "object_seen", "entity_id": "red_block_1", "area_id": "work_area", "label": "red_block",
        "location_id": "pickup_zone"}
    assert set(obs["attrs"]) == BASE_ATTRS | {"xy_m", "xy_sigma_m"}
    x, y = obs["attrs"]["xy_m"]
    assert floor_project(x, y, **SMALL) == pytest.approx((206.5, 133.0), abs=0.3)   # the blob's floor contact
    assert 0.001 < obs["attrs"]["xy_sigma_m"] < 0.05
    detect = next(r for r in log if r["kind"] == "detect")
    assert detect["blobs"][0]["xy_m"] == [x, y]


@pytest.mark.parametrize("extra, why", [
    ({"image": {"width": 640, "height": 480, "path": "runs/teach/f.png", "sha256": "d" * 64}},
     "the snapshot is 320x240, the floor was taught on 640x480"),
    ({"topic": "/other/image_raw"}, "the floor was taught on camera /other/image_raw"),
])
def test_inspect_area_without_a_matching_floor_adds_no_floor_point(root, extra, why):
    write_floor(root, **extra)
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, _, log = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(red_at=(200, 120))))
    assert out.status == "succeeded" and set(out.observations[0]["attrs"]) == BASE_ATTRS
    detect = next(r for r in log if r["kind"] == "detect")
    assert why in detect["floor"], detect["floor"]


def test_inspect_area_without_a_floor_teach_logs_none(root):
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, _, log = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(red_at=(200, 120))))
    assert set(out.observations[0]["attrs"]) == BASE_ATTRS
    assert "no floor teach" in next(r for r in log if r["kind"] == "detect")["floor"]


def test_acceptance_rejects_with_the_skill_precheck_code(root):
    from hive_agent.core import acceptance
    from hive_agent.core.skills import Catalog
    env = env_of(root, LIDAR)
    entry = registry.table(env)["scan_route"]
    catalog = Catalog(env.body, conformance=False, implemented={"scan_route": entry[0]},
                      prechecks={"scan_route": entry[2]})
    envelope = {"schema_version": "hive.task-envelope.v1", "run_id": "r1", "mission_id": "m1", "revision": 1,
                "task_id": "t1", "attempt_id": "a1", "robot_id": LIDAR, "skill": "scan_route",
                "params": {"route_id": "pickup_corridor"}, "timeout_s": 60}
    goal = acceptance.GoalFields("r1", "a1", LIDAR, "scan_route", json.dumps(envelope))
    run_view = acceptance.RunView("r1", frozenset(), None)
    stale = acceptance.decide(goal, robot_id=LIDAR, run=run_view, catalog=catalog,
                              health=HealthView(("sensor lidar: Timeout",), "idle", frozenset()))
    assert stale.code == "SENSOR_STALE"
    ok = acceptance.decide(goal, robot_id=LIDAR, run=run_view, catalog=catalog, health=health("lidar"))
    assert ok is None
    untaught = json.dumps(dict(envelope, params={"route_id": "back_corridor"}))
    goal2 = acceptance.GoalFields("r1", "a1", LIDAR, "scan_route", untaught)
    assert acceptance.decide(goal2, robot_id=LIDAR, run=run_view, catalog=catalog,
                             health=health("lidar")).code == "ROUTE_NOT_TAUGHT"


def test_health_counts_no_sensor_fresh_in_a_stale_snapshot():
    from hive_agent.core import health as hl
    snap = hl.HealthSnapshot(taken_at=100.0, mcp_alive=True, sensors={"lidar": hl.Check(True)})
    assert hl.evaluate(snap, 101.0).sensors_ok == frozenset({"lidar"})
    assert hl.evaluate(snap, 100.0 + hl.MAX_AGE_S + 1).sensors_ok == frozenset()
    dead = hl.HealthSnapshot(taken_at=100.0, mcp_alive=False, sensors={"lidar": hl.Check(True)})
    assert hl.evaluate(dead, 101.0).sensors_ok == frozenset()


def test_inspect_area_absent(root):
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, _, _ = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame()))
    assert out.result == {"found": []}
    assert out.observations == [{"kind": "object_absent", "entity_id": "work_area:red_block", "area_id": "work_area",
                                 "label": "red_block"}]


def test_inspect_area_outside_the_area_polygon_is_absent(root):
    params = {"area_id": "pickup_zone", "object_query": {"label": "red_block"}}
    out, _, _ = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(red_at=(30, 200))))
    assert out.observations[0]["kind"] == "object_absent"


def test_inspect_area_blackout_is_never_absent(root):
    params = {"area_id": "work_area", "object_query": {"label": "red_block"}}
    out, _, _ = run(env_of(root, CAMERA), "inspect_area", params, FakeCar(image=frame(flat=True)))
    assert out.status == "failed" and out.error["code"] == "IMAGE_UNUSABLE" and out.observations == []
