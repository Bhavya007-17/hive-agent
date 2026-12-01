"""A10: navigate_to for a tracked body (gripper_01 on the laptop: no sensors of its own; lidar_01's peer localizer
gives its map pose, localization state and /hive/track_state). Refusals first: the track state message, the
cached track state in health, prechecks (no perception.navigate_to_tracked, a lost / ambiguous / moving-observer /
foreign / other-epoch track, an unconfirmed track whose strip ahead is not free), a decoy that never confirms, a
confirm strip that closed since acceptance, a loss mid-route or after Nav2's success (LOCALIZATION_INVALID, never
arrived), too few fresh updates in the bounds; then the confirm drive, the arrival on N fresh updates, the plan
without the confirm drive once the track is ok, and the fleet report listing the places."""
import asyncio
import dataclasses
import itertools
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from hive_agent.act import agenticros as ar
from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError, MissionResult
from hive_agent.body import load_body
from hive_agent.core import health as hl
from hive_agent.core import outcome as oc
from hive_agent.core.health import HealthView, LocalizationState, TrackState
from hive_agent.core.skills import SkillContext
from hive_agent.skills import base, navigate, registry
from hive_agent.skills import step_plan as sp
from hive_agent.teach import store
from teach_builders import place_entry

REPO = Path(__file__).resolve().parents[2]
GRIPPER, LIDAR = "gripper_01", "lidar_01"
PICKUP = (3.4, 2.4, math.pi / 2)   # a taught pickup_zone pose of gripper_01 (map frame)
START = (0.55, 0.55, 0.0)
EPOCH = 3
POSE_TOPIC, STATE_TOPIC, TRACK_TOPIC = "/hive/robot_pose", "/hive/localization_state", "/hive/track_state"
GUARD_TOPIC = "/hive/guard_state"
PARAMS = {"location_id": "pickup_zone", "route_id": "pickup_corridor"}
NO_POSE = AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once", "Timeout waiting for message on /hive/robot_pose")
CONFIRMED_REASONS = (None, "observer_lost", "observer_epoch", "observer_moving", "sigma")


def track_doc(reason=None, epoch=EPOCH, strip_free=True, tracked=GRIPPER, confirm=None):
    return {"schema": "hive.track-state.v1", "tracked": tracked, "observer": LIDAR, "ok": reason is None,
            "reason": reason, "epoch": epoch, "confirmed": reason in CONFIRMED_REASONS, "strip_free": strip_free,
            "strip_m": 0.1625, "lost": reason == "lost", "ambiguous": reason == "ambiguous", "updates": 40,
            "age_s": 0.05, "sigma_xy_m": 0.01, "candidates": 1, "confirm": confirm}


def track_msg(**kw):
    return {"data": json.dumps(track_doc(**kw))}


def pose_msg(k, x, y, yaw, frame="map"):
    return {"header": {"stamp": {"sec": 5000 + k, "nanosec": 0}, "frame_id": frame},
            "pose": {"position": {"x": x, "y": y, "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


def answer(capability, status="ok", step_status="ok", **outputs):
    out = {"success": True, "goal_status": 4, "error_code": 0, "error_msg": ""}
    if capability == "path_check":
        out["path"] = {"header": {"frame_id": "map"}, "poses": [base.map_pose(*START), base.map_pose(*PICKUP)]}
    out.update(outputs)
    return MissionResult(status=status, summary="FAKE", steps=({"id": "x", "status": step_status, "outputs": out},),
                         raw={})


ABORTED = answer("nav_goal", "failed", "failed", success=False, goal_status=6, error_code=100,
                 error_msg="controller failed")


def _yaw_of(goal):
    q = goal["pose"]["pose"]["orientation"]
    return math.atan2(2 * q["w"] * q["z"], 1 - 2 * q["z"] * q["z"])


class TrackedCar:
    """A tracked car behind its peer localizer. reason: the ok rule's first failing row (None = ok). A timed move
    confirms an unconfirmed track when `confirms` (a decoy never does). A nav_goal that succeeds puts the car at the
    goal; `after_nav` then sets the reason (a loss mid-route answers `navs`, e.g. ABORTED). robot_pose: a new stamp
    per read while ok, at the car plus the next `offsets` entry once it navigated; none while not ok (the server's
    subscribe timeout). `strip_free` is the localizer's confirm strip; `strips` overrides it read by read.
    `guard`: the modes its /hive/guard_state gives read by read, the last one kept (None: unreadable); a timed move
    sent while the guard is not idle is dropped, as the guard drops it during an estop latch."""

    def __init__(self, reason="unconfirmed", confirms=True, strip_free=True, strips=None, offsets=None,
                 after_nav=None, navs=None, paths=None, guard=("idle",)):
        self.reason, self.confirms, self.strip_free, self.strips = reason, confirms, strip_free, list(strips or [])
        self.guard, self.guard_now, self.dropped = list(guard), "idle", []
        self.offsets, self.after_nav = iter(offsets or []), after_nav
        self.navs, self.paths = list(navs or []), list(paths or [])
        self.at, self.k, self.navigated = START, 0, False
        self.reads, self.missions, self.timed = [], [], []

    async def read(self, topic, mtype, timeout_ms):
        self.reads.append(topic)
        if topic == STATE_TOPIC:
            msg = {"data": json.dumps({"ok": self.reason is None, "epoch": EPOCH, "age_s": 0.05})}
        elif topic == TRACK_TOPIC:
            strip = self.strips.pop(0) if self.strips else self.strip_free
            msg = track_msg(reason=self.reason, strip_free=strip)
        elif topic == GUARD_TOPIC:
            self.guard_now = self.guard.pop(0) if len(self.guard) > 1 else self.guard[0]
            if self.guard_now is None:
                raise NO_POSE
            msg = {"data": json.dumps({"mode": self.guard_now, "ts": 1.0})}
        elif topic == POSE_TOPIC:
            if self.reason is not None:
                raise NO_POSE
            await asyncio.sleep(0.02)  # a pose period, compressed
            self.k += 1
            dx, dy, dyaw = next(self.offsets, (0.0, 0.0, 0.0)) if self.navigated else (0.0, 0.0, 0.0)
            msg = pose_msg(self.k, self.at[0] + dx, self.at[1] + dy, self.at[2] + dyaw)
        else:
            raise AssertionError(f"navigate_to read {topic}")
        return SimpleNamespace(message=msg, truncated=False)

    async def publish(self, topic, mtype, msg):
        assert (topic, mtype) == (ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE)
        if self.guard_now != "idle":
            self.dropped.append(json.loads(msg["data"]))
            return
        self.timed.append(json.loads(msg["data"]))
        if self.reason == "unconfirmed" and self.confirms:
            self.reason = None

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        (step,) = steps
        cap, goal = step["capability"], step["inputs"]["goal"]
        self.missions.append({"capability": cap, "goal": goal, "timeout_s": timeout_s, "mission_id": mission_id})
        queue = self.paths if cap == "path_check" else self.navs
        reply = queue.pop(0) if queue else answer(cap)
        if reply == "hang":
            await asyncio.sleep(3600)
        if cap == "nav_goal":
            self.navigated = True
            if self.after_nav is not None:
                self.reason = self.after_nav
            if reply.status == "ok" and reply.steps[0]["outputs"].get("goal_status") == 4:
                p = goal["pose"]["pose"]["position"]
                self.at = (p["x"], p["y"], _yaw_of(goal))
        return mission_id, dataclasses.replace(reply, steps=tuple({**s, "id": step["id"]} for s in reply.steps))

    def capabilities(self):
        return [m["capability"] for m in self.missions]


def _arena_text():
    return (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    (r / "arena" / "arena.laptop.yaml").write_text(_arena_text().rstrip("\n") + "\n", encoding="utf-8")
    store.write_entry(r, "laptop", "places", "pickup_zone", GRIPPER, place_entry(pose=PICKUP, epoch=EPOCH))
    return r


@pytest.fixture(autouse=True)
def quick_nav_ready(monkeypatch):
    monkeypatch.setattr(navigate, "NAV_READY_S", 0.05)
    monkeypatch.setattr(navigate, "CONFIRM_WAIT_MS", 300)


def env_of(root, robot=GRIPPER):
    body = load_body(REPO / "robots", robot, "laptop")
    return base.SkillEnv(robot_id=robot, body=body, profile="laptop", root=root)


def cached(ok):
    """The instance's cached health JSON as a plan sees it (ctx.health())."""
    return {"problems": [], "guard_mode": "idle",
            "snapshot": {"localization": {"ok": True, "error": "", "state": {"ok": ok, "epoch": EPOCH,
                                                                              "age_s": 0.05}}}}


def run(env, car, params=PARAMS, health_json=None, attempt="1.t1.a1-test"):
    plans, locations = [], []
    ctx = SkillContext(lambda fraction: None, car, attempt_id=attempt, run_id="run-test", publish_plan=plans.append,
                       health=lambda: health_json if health_json is not None else cached(car.reason is None),
                       beliefs=lambda: {"carried_object": None, "location_id": "parked"},
                       set_location=locations.append)
    out = asyncio.run(registry.table(env)["navigate_to"][1](ctx, params))
    log = [json.loads(line) for line in
           (env.runs_dir / "run-test" / f"{attempt}.jsonl").read_text(encoding="utf-8").splitlines()]
    return SimpleNamespace(out=out, plans=plans, locations=locations, log=log, ctx=ctx)


def track(reason=None, epoch=EPOCH, strip_free=True, tracked=GRIPPER):
    return hl.track_state_of(track_msg(reason=reason, epoch=epoch, strip_free=strip_free, tracked=tracked))


def health(ok=False, epoch=EPOCH, tr="unconfirmed", track_error=""):
    """The cached HealthView of a tracked body: localization ok iff the track is (both from the localizer)."""
    loc = LocalizationState(ok, epoch, 0.05)
    state = tr if isinstance(tr, TrackState) or tr is None else track(None if ok else tr, epoch)
    return HealthView((), "idle", frozenset(), loc, "", "", state, track_error)


def precheck(root, params=PARAMS, view=None):
    return registry.table(env_of(root))["navigate_to"][2](params, view or health())


# ------------------------------------------------------------------ the track state message (refusals first)


@pytest.mark.parametrize("doc", [
    {**track_doc(), "schema": "hive.track-state.v0"},
    {k: v for k, v in track_doc().items() if k != "strip_free"},
    {**track_doc(), "ok": True, "reason": "lost"},                         # ok with a reason
    {**track_doc(reason="lost"), "ok": True, "reason": None, "confirmed": False},  # ok unconfirmed
    {**track_doc(), "ok": False},                                          # not ok without a reason
    {**track_doc(reason="far_away")},                                      # a reason outside the ok rule
    {**track_doc(), "epoch": -1}, {**track_doc(), "epoch": 2.0}, {**track_doc(), "epoch": True},
    {**track_doc(), "tracked": "Gripper"}, {**track_doc(), "strip_free": 1}, {**track_doc(), "confirm": [1]},
])
def test_a_malformed_track_state_raises(doc):
    with pytest.raises(ValueError):
        hl.track_state_of({"data": json.dumps(doc)})


@pytest.mark.parametrize("message", [None, {"data": "not json"}, {"data": 3}, {"ranges": []}])
def test_a_track_state_without_json_text_raises(message):
    with pytest.raises(ValueError):
        hl.track_state_of(message)


def test_a_track_state_parses():
    got = hl.track_state_of(track_msg(reason="unconfirmed", strip_free=False))
    assert got == TrackState(GRIPPER, False, "unconfirmed", EPOCH, False, False, None)


# ------------------------------------------------------------------ the track state in the cached health


class TrackClient:
    pid = 1

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def read(self, topic, mtype, timeout_ms):
        self.calls.append(topic)
        if topic != TRACK_TOPIC:
            raise AssertionError(topic)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return SimpleNamespace(message=self.answer, truncated=False)


def poll(client, tracked=True):
    return asyncio.run(hl.poll_once(client, (), guarded=False, track=(TRACK_TOPIC, "std_msgs/msg/String")
                                    if tracked else None, clock=lambda: 100.0))


@pytest.mark.parametrize("answer", [{"data": "{}"}, NO_POSE, TimeoutError("x")])
def test_an_unreadable_track_state_is_none_with_the_error(answer):
    view = hl.evaluate(poll(TrackClient(answer)), 101.0)
    assert view.track is None and view.track_error.startswith("track_state:") and view.ok


def test_a_stale_snapshot_or_a_dead_server_has_no_track_state():
    stale = hl.evaluate(poll(TrackClient(track_msg())), 100.0 + hl.MAX_AGE_S + 1)
    assert stale.track is None and "stale" in stale.track_error
    dead = hl.evaluate(poll(None), 101.0)
    assert dead.track is None and dead.track_error


def test_the_track_state_is_cached_and_shown_in_the_health_json():
    snap = poll(TrackClient(track_msg(reason="unconfirmed")))
    view = hl.evaluate(snap, 101.0)
    assert view.ok and view.track == track("unconfirmed")
    assert snap.as_dict(101.0)["track"]["state"]["reason"] == "unconfirmed"


def test_a_body_that_is_not_tracked_never_reads_the_track_state():
    client = TrackClient(track_msg())
    snap = poll(client, tracked=False)
    assert client.calls == [] and snap.track is None and "track" not in snap.as_dict(101.0)
    assert hl.evaluate(snap, 101.0).track is None


# ------------------------------------------------------------------ prechecks (refusals first)


def test_precheck_without_perception_navigate_to_tracked_is_not_ready(root):
    path = root / "arena" / "arena.laptop.yaml"
    lines, kept, skip = path.read_text(encoding="utf-8").splitlines(), [], False
    for line in lines:
        if line.startswith("  navigate_to_tracked:"):
            skip = True
        elif skip and not line.startswith("    "):
            skip = False
        if not skip:
            kept.append(line)
    assert len(kept) < len(lines)
    path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    code, message = precheck(root, view=health(ok=True, tr=None))
    assert code == "not_ready" and "perception.navigate_to_tracked" in message


@pytest.mark.parametrize("view, words", [
    (health(tr="lost"), "lost"),
    (health(tr="ambiguous"), "ambiguous"),
    (health(tr="observer_moving"), "observer_moving"),
    (health(tr="sigma"), "sigma"),
    (health(tr="unconfirmed", epoch=4), "epoch 4"),                       # another observer epoch: re-teach
    (health(tr=track("unconfirmed", strip_free=False)), "strip"),          # the confirm drive cannot run
    (health(tr=track("unconfirmed", tracked="camera_01")), "camera_01"),   # someone else's track
    (health(tr=None, track_error="track_state: Timeout waiting"), "Timeout waiting"),  # unknown: never ok
    (HealthView((), "idle", frozenset(), None, "localization_state: no state", "", track("unconfirmed"), ""),
     "no state"),
])
def test_precheck_rejects_a_track_that_is_not_ok_and_not_confirmable(root, view, words):
    code, message = precheck(root, view=view)
    assert code == "LOCALIZATION_INVALID" and words in message, message


def test_precheck_passes_an_ok_track_or_an_unconfirmed_one_with_the_strip_free(root):
    assert precheck(root, view=health(ok=True, tr=None)) is None
    assert precheck(root, view=health(ok=True)) is None
    assert precheck(root, view=health(tr="unconfirmed")) is None


def test_the_lidar_body_keeps_the_slam_precheck(root):
    store.write_entry(root, "laptop", "places", "dropoff_zone", LIDAR, place_entry(pose=(2.0, 1.0, 1.57), epoch=EPOCH))
    view = HealthView((), "idle", frozenset({"lidar"}), LocalizationState(False, EPOCH, None), "", "",
                      track("unconfirmed"), "")
    code, _ = registry.table(env_of(root, LIDAR))["navigate_to"][2]({"location_id": "dropoff_zone",
                                                                     "route_id": None}, view)
    assert code == "LOCALIZATION_INVALID"  # a track state never makes a SLAM body's lost localization ok


# ------------------------------------------------------------------ failures of a run (refusals first)


def test_a_decoy_never_confirms_and_sends_no_nav_mission(root):
    car = TrackedCar(confirms=False)
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID"
    assert "did not confirm" in r.out.error["message"]
    assert len(car.timed) == 1 and car.missions == [] and r.locations == [None]  # the confirm drive moved it


def test_a_confirm_strip_closed_since_acceptance_drives_nothing(root):
    car = TrackedCar(strip_free=False)
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID"
    assert "strip" in r.out.error["message"] and car.timed == [] and car.missions == [] and r.locations == []


@pytest.mark.parametrize("reason", ["lost", "ambiguous", "observer_moving"])
def test_a_track_lost_since_acceptance_drives_nothing(root, reason):
    car = TrackedCar(reason=reason)
    r = run(env_of(root), car, health_json=cached(False))
    assert r.out.error["code"] == "LOCALIZATION_INVALID" and reason in r.out.error["message"]
    assert car.timed == [] and car.missions == [] and r.locations == []


@pytest.fixture
def quick_guard_wait(monkeypatch):
    monkeypatch.setattr(navigate, "GUARD_READY_WAIT_MS", 300)


@pytest.mark.parametrize("modes, code, words", [
    (("estop",), "LOCALIZATION_INVALID", "estop"),          # a latch that never ends (an operator estop)
    (("nav",), "LOCALIZATION_INVALID", "nav"),              # someone else drives it
    ((None,), "LOCALIZATION_INVALID", "unreadable"),        # no guard state: unknown is never idle
    (("override",), "MANUAL_OVERRIDE", "override"),         # a foreign /cmd_vel publisher
])
def test_bad_a_guard_that_is_not_idle_gets_no_confirm_drive(root, quick_guard_wait, modes, code, words):
    car = TrackedCar(guard=modes)
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == code, r.out.error
    assert words in r.out.error["message"] and car.timed == [] and car.dropped == [] and car.missions == []
    assert r.locations == []  # nothing moved: the location is not forgotten


def test_the_confirm_drive_waits_out_a_reset_estop_latch(root):
    """A run reset estops every car just before the goal: the guard latches estop for latch_s and drops a timed move
    meanwhile. confirm_ready waits until the guard is idle, then the confirm drive runs and is not dropped."""
    car = TrackedCar(guard=("estop", "estop", "estop", "idle"))
    r = run(env_of(root), car)
    assert r.out.status == "succeeded", r.out.error
    assert car.dropped == [] and len(car.timed) == 1 and car.reads.count(GUARD_TOPIC) == 4
    ready = next(line for line in r.log if line["kind"] == "confirm_ready")
    assert ready["guard_reads"] == 4


def test_a_loss_mid_route_is_localization_invalid_whatever_nav2_answers(root):
    car = TrackedCar(after_nav="lost", navs=[ABORTED])
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID"
    assert "lost" in r.out.error["message"] and "error_code 100" in r.out.error["message"]
    assert r.locations == [None, None]  # the confirm drive, then the nav goal


def test_a_nav_failure_with_the_track_still_ok_keeps_its_code(root):
    car = TrackedCar(navs=[ABORTED])
    r = run(env_of(root), car)
    assert r.out.error["code"] == "nav_failed"


def test_a_loss_after_nav2_success_is_never_an_arrival(root):
    car = TrackedCar(after_nav="lost")   # Nav2 says succeeded; the track is gone: no fresh pose
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "LOCALIZATION_INVALID"
    assert r.locations == [None, None] and not any(line["kind"] == "arrival" for line in r.log)


def test_too_few_fresh_updates_in_the_bounds_is_not_arrived(root):
    far = (0.5, 0.0, 0.0)
    car = TrackedCar(offsets=itertools.cycle([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), far]))  # never 3 in a row
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "NOT_ARRIVED"
    assert "of 3 consecutive" in r.out.error["message"] and r.locations == [None, None]


def test_a_pose_read_cut_short_by_the_arrival_window_is_not_arrived_not_stale(root, monkeypatch):
    """The window's last read gets only the time left (min(pose_ms, remaining)); no pose in it is the end of the
    window, NOT_ARRIVED, not a silent localizer. Seen as a flake of the test above: ~1 ms left truncated to a 0 ms
    read_newer, NoNewMessage after 0 reads, SENSOR_STALE."""
    real, full = navigate.reading.read_newer, []

    async def cut_short(client, topic, mtype, timeout_ms, **kw):
        if topic == POSE_TOPIC and full and timeout_ms < max(full):  # the window's last, shortened read
            await asyncio.sleep(timeout_ms / 1000)
            raise navigate.reading.NoNewMessage(topic, kw.get("after"), timeout_ms, 0)
        if topic == POSE_TOPIC:
            full.append(timeout_ms)
        return await real(client, topic, mtype, timeout_ms, **kw)

    monkeypatch.setattr(navigate.reading, "read_newer", cut_short)
    far = (0.5, 0.0, 0.0)
    car = TrackedCar(offsets=itertools.cycle([(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), far]))  # never 3 in a row
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "NOT_ARRIVED", r.out.error
    assert "of 3 consecutive" in r.out.error["message"]


def test_a_full_pose_period_without_a_pose_in_the_arrival_window_is_still_stale(root, monkeypatch):
    """Only the window's shortened last read is the window's end; a full pose period with no pose is a silent
    localizer (occluded past the coast limit): SENSOR_STALE, as before."""
    real = navigate.reading.read_newer
    calls = []

    async def silent_after_two(client, topic, mtype, timeout_ms, **kw):
        if topic == POSE_TOPIC and car.navigated:
            calls.append(timeout_ms)
            if len(calls) > 2:
                raise navigate.reading.NoNewMessage(topic, kw.get("after"), timeout_ms, 1)
        return await real(client, topic, mtype, timeout_ms, **kw)

    monkeypatch.setattr(navigate.reading, "read_newer", silent_after_two)
    car = TrackedCar()
    r = run(env_of(root), car)
    assert r.out.status == "failed" and r.out.error["code"] == "SENSOR_STALE", r.out.error
    assert calls[-1] == max(calls)  # a full pose period, not a shortened read


def test_a_cancel_mid_route_propagates_and_commits_no_effect(root):
    env, car = env_of(root), TrackedCar(navs=["hang"])
    locations = []
    ctx = SkillContext(lambda fraction: None, car, attempt_id="1.t1.a1-test", run_id="run-test",
                       health=lambda: cached(False), set_location=locations.append)

    async def main():
        task = asyncio.ensure_future(registry.table(env)["navigate_to"][1](ctx, PARAMS))
        while "nav_goal" not in car.capabilities():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(asyncio.wait_for(main(), 20))
    assert locations == [None, None] and ctx.effect_possible is False
    assert oc.interrupted("cancel", effect_possible=ctx.effect_possible).status == "canceled"


# ------------------------------------------------------------------ the confirm drive and the arrival


def test_navigate_to_confirms_the_track_then_arrives_on_fresh_updates(root):
    env = env_of(root)
    # the first pose after Nav2's success is the fresh_pose check's; the arrival's first read is out of bounds
    car = TrackedCar(offsets=[(0.0, 0.0, 0.0), (0.3, 0.0, 0.0), (0.05, 0.0, 0.0), (0.0, 0.05, 0.0),
                              (0.02, 0.02, 0.0)])
    r = run(env, car)
    assert r.out.status == "succeeded", r.out.error
    assert r.out.result == {"location_id": "pickup_zone", "carried_object": None}
    assert r.locations == [None, None, "pickup_zone"] and r.ctx.effect_possible is False
    (published,) = r.plans
    plan = sp.StepPlan.model_validate(published)
    assert sp.plan_problems(plan, env.body) == [] and plan.commit_point == "report"
    ids = [s.id for s in plan.steps]
    assert ids[:6] == ["fresh_track", "track", "confirm_ready", "confirm_track", "confirmed", "nav_ready"]
    steps = {s.id: s for s in plan.steps}
    assert steps["confirm_track"].primitive == "timed_move"
    assert steps["confirm_track"].args == {"v": 0.25, "w": 0.0, "duration_s": 0.3}
    assert steps["confirm_ready"].args == {"check": "confirm_ready", "timeout_ms": navigate.GUARD_READY_WAIT_MS}
    assert ids.index("confirm_track") < ids.index("path") < ids.index("nav") < ids.index("arrived")
    (move,) = car.timed
    assert (move["v"], move["w"], move["duration_s"]) == (0.25, 0.0, 0.3)
    assert car.capabilities() == ["path_check", "nav_goal"]
    arrival = next(line for line in r.log if line["kind"] == "arrival")
    assert arrival["updates"] == 3 and arrival["needed"] == 3 and arrival["reads"] == 4  # the first read was out
    assert arrival["xy_error_m"] <= 0.2 and arrival["epoch"] == EPOCH and arrival["tracked"] is True


def test_an_ok_track_plans_no_confirm_drive(root):
    env, car = env_of(root), TrackedCar(reason=None)
    r = run(env, car)
    assert r.out.status == "succeeded", r.out.error
    plan = sp.StepPlan.model_validate(r.plans[0])
    assert "confirm_track" not in [s.id for s in plan.steps] and car.timed == []
    assert r.locations == [None, "pickup_zone"]  # the nav goal's unknown, then the verified arrival
    assert [s.primitive for s in plan.steps][:3] == ["check_fresh", "read", "classify"]


def test_an_unknown_cached_health_plans_the_confirm_drive(root):
    env, car = env_of(root), TrackedCar(reason=None)
    r = run(env, car, health_json={})
    assert r.out.status == "succeeded", r.out.error
    assert "confirm_track" in [s["id"] for s in r.plans[0]["steps"]] and len(car.timed) == 1  # strip free: harmless
    assert r.locations == [None, None, "pickup_zone"]


def test_the_tracked_plan_is_bounded_with_its_waits():
    step = {"primitive": "wait", "args": {"seconds": 3.0}}
    assert base.step_seconds(step) == 3.0
    poll = {"primitive": "classify", "args": {"check": "confirmed", "timeout_ms": 3000}}
    assert base.step_seconds(poll) == 3.0
    ready = {"primitive": "classify", "args": {"check": "confirm_ready", "timeout_ms": navigate.GUARD_READY_WAIT_MS}}
    assert base.step_seconds(ready) == navigate.GUARD_READY_WAIT_MS / 1000


# ------------------------------------------------------------------ the fleet report


def test_the_fleet_report_lists_the_tracked_places_while_confirmable(root):
    env = env_of(root)
    skill = registry.SKILLS["navigate_to"]
    view = env.view()
    for ok_view in (health(), health(ok=True)):
        assert skill.ready_problem(env, view, None, ok_view) is None
        assert skill.listed(env, view, ok_view) == ["pickup_zone"]
    lost = health(tr="lost")
    assert skill.ready_problem(env, view, None, lost)[0] == "LOCALIZATION_INVALID"
    assert skill.listed(env, view, lost) == ()
    assert skill.listed(env, view, health(epoch=4)) == []  # another observer epoch: the place is not listed
