"""A13: search_object / approach_object (skills/seek.py), the camera car alone by its own camera. Bad cases first:
the params, the prechecks (no setup, unknown facts, a label without colour, no taught stop, a moving or stale car)
and the fleet report; then whole attempts against a fake camera car: its pose, the blocks on the floor, and its
camera's frames rendered through the laptop body's pinhole. Every move the car makes is checked against what it saw
just before: an approach step without a fresh sighting of exactly one block is a violation. Emulator truth never
reaches the skill: the world answers reads, publishes, estops and snapshots only."""
import asyncio
import dataclasses
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from hive_agent.act.agenticros import COMMAND_EXPIRED, GUARD_TIMED_TOPIC, AgenticRosError, Snapshot
from hive_agent.body import load_body
from hive_agent.core.health import GUARD_STATE_TOPIC, HealthView
from hive_agent.core.skills import SkillContext
from hive_agent.skills import base, camera_pose, registry, seek
from hive_agent.teach import store
from teach_builders import approach_entry

REPO = Path(__file__).resolve().parents[2]
ROBOT = "camera_01"
CAMERA_TOPIC = "/camera/camera/color/image_raw"
RED, GREEN = (0, 0, 220), (0, 200, 0)
# the laptop body's camera (robots/camera_01.emulated.yaml): 640x480, hfov 69 deg, 10 cm ahead of the axle, 12 cm up,
# pitched 12 deg down; the body's front is 13 cm ahead of the axle
F = 320 / math.tan(math.radians(34.5))
CX, CY = 319.5, 239.5
MOUNT_X, MOUNT_Z, PITCH, FRONT = 0.10, 0.12, math.radians(12.0), 0.13
HALF = 0.025  # a 5 cm block
STOP_ROW = 305  # the bottom row of a block whose near edge is 0.30 m ahead of the front, through this pinhole
LOOK_TOL_RAD = math.atan(20 / F)  # center_tol_px 20 of the laptop arena as a bearing


# ------------------------------------------------------------------ the tree


def _arena_text(drop=(), replace=()):
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    for old, new in replace:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    out, skip = [], False
    for line in text.splitlines():
        key = line.strip().split(":")[0]
        if line.startswith("  ") and not line.startswith("   ") and key in drop:
            skip = True
            continue
        if skip and line.startswith("    "):
            continue
        skip = False
        out.append(line)
    return "\n".join(out).rstrip("\n") + "\n"


def make_root(tmp_path, drop=(), replace=(), stop=True, topic=CAMERA_TOPIC):
    r = tmp_path / "repo"
    (r / "arena").mkdir(parents=True)
    (r / "arena" / "arena.laptop.yaml").write_text(_arena_text(drop, replace), encoding="utf-8")
    shutil.copytree(REPO / "robots", r / "robots")
    if stop:
        store.write_approach(r, "laptop", ROBOT, approach_entry(topic=topic, stop_row=STOP_ROW))
    return r


@pytest.fixture
def root(tmp_path):
    return make_root(tmp_path)


def env_of(root, body=None):
    return base.SkillEnv(robot_id=ROBOT, body=body or load_body(REPO / "robots", ROBOT, "laptop"), profile="laptop",
                         root=root, runs_dir=root / "runs")


def health(guard="idle", sensors=("camera",), lease=""):
    return HealthView((), guard, frozenset(sensors), None, "", observer_lease=lease)


def precheck(root, skill, params, h=None, body=None):
    return registry.table(env_of(root, body))[skill][2](params, h or health())


def report(root, skill, h=None, body=None):
    return registry.table(env_of(root, body))[skill][3](h or health())


def without(body, *keys):
    return dataclasses.replace(body, facts={k: v for k, v in body.facts.items() if k not in keys})


# ------------------------------------------------------------------ params, prechecks, report (refusals first)


def test_the_registry_serves_search_and_approach():
    assert {"search_object", "approach_object"} <= set(registry.SKILLS)
    body = load_body(REPO / "robots", ROBOT, "laptop")
    assert {"search_object", "approach_object"} <= set(body.skills)


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
@pytest.mark.parametrize("params", [{}, {"label": "red_block", "area_id": "work_area"}, {"label": "Red Block"},
                                    {"label": 3}, {"object_id": "red_block"}, None])
def test_params_are_exactly_a_label(skill, params):
    assert registry.table(env_of(Path("/nonexistent")))[skill][0](params) is not None


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_bad_a_label_without_a_colour_profile_is_not_observable(root, skill):
    code, why = precheck(root, skill, {"label": "yellow_block"})
    assert code == "not_observable" and "yellow_block" in why


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
@pytest.mark.parametrize("guard", ["timed", "nav", "direct", "override", None])
def test_bad_a_car_that_is_not_stationary_is_not_ready(root, skill, guard):
    code, why = precheck(root, skill, {"label": "red_block"}, health(guard=guard))
    assert code == "not_ready" and "stationary" in why and str(guard) in why


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_an_estop_latch_is_stationary_at_acceptance(root, skill):
    # skill_goal's (and a mission's) fleet reset estops every car just before the goal: the guard holds zero for its
    # 1 s latch. The first look's still step waits for idle before any move (pilot 2026-12-02: rejected otherwise).
    assert precheck(root, skill, {"label": "red_block"}, health(guard="estop")) is None


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_bad_a_stale_camera_is_refused(root, skill):
    code, _ = precheck(root, skill, {"label": "red_block"}, health(sensors=()))
    assert code == base.SENSOR_STALE


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_bad_an_observer_lease_keeps_the_car_still(root, skill):
    code, _ = precheck(root, skill, {"label": "red_block"}, health(lease="lidar_01 tracks this car"))
    assert code == base.OBSERVER_LEASE


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
@pytest.mark.parametrize("key", ["camera.hfov_deg", "deadband.w_start_radps", "deadband.wheel_start_mps",
                                 "drive.wheel_base_m"])
def test_bad_an_unknown_fact_is_not_ready_never_a_default(root, skill, key):
    body = without(load_body(REPO / "robots", ROBOT, "laptop"), key)
    code, why = precheck(root, skill, {"label": "red_block"}, body=body)
    assert code == "not_ready" and key in why and "never a default" in why
    assert report(root, skill, body=body)[0][0] == "not_ready"


def test_bad_approach_needs_the_straight_floor_too(root):
    body = without(load_body(REPO / "robots", ROBOT, "laptop"), "deadband.v_start_mps")
    assert precheck(root, "approach_object", {"label": "red_block"}, body=body)[0] == "not_ready"
    assert precheck(root, "search_object", {"label": "red_block"}, body=body) is None   # search never drives


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_bad_no_policy_on_the_profile_is_not_ready(tmp_path, skill):
    root = make_root(tmp_path, drop=(skill,), stop=skill != "approach_object")   # a stop needs the policy
    code, why = precheck(root, skill, {"label": "red_block"})
    assert code == "not_ready" and f"perception.{skill}" in why


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_bad_a_floor_turn_above_the_safety_cap_is_not_ready(root, skill):
    body = load_body(REPO / "robots", ROBOT, "laptop")
    body = dataclasses.replace(body, safety={**body.safety, "w_max_radps": 1.0})
    code, why = precheck(root, skill, {"label": "red_block"}, body=body)
    assert code == "not_ready" and "w_max_radps" in why


def test_bad_approach_without_a_taught_stop_is_approach_untaught(tmp_path):
    root = make_root(tmp_path, stop=False)
    code, why = precheck(root, "approach_object", {"label": "red_block"})
    assert code == seek.APPROACH_UNTAUGHT and "teach approach" in why
    assert report(root, "approach_object")[0][0] == seek.APPROACH_UNTAUGHT
    assert precheck(root, "search_object", {"label": "red_block"}) is None   # search needs no stop


def test_bad_a_stop_taught_on_another_camera_is_approach_untaught(tmp_path):
    root = make_root(tmp_path, topic="/camera/other/image_raw")
    assert precheck(root, "approach_object", {"label": "red_block"})[0] == seek.APPROACH_UNTAUGHT


@pytest.mark.parametrize("skill", ["search_object", "approach_object"])
def test_ready_when_set_up_still_and_fresh(root, skill):
    assert precheck(root, skill, {"label": "red_block"}) is None
    assert precheck(root, skill, {"label": "blue_block"}) is None
    assert report(root, skill) == (None, {})   # no report list: the labels are the arena's, not the fleet's


def test_the_skills_need_no_camera_epoch(root):
    # camera-relative: a car moved since its areas were taught still searches and approaches
    camera_pose.bump(root / "runs", "laptop", ROBOT, "moved")
    assert precheck(root, "search_object", {"label": "red_block"}) is None
    assert precheck(root, "approach_object", {"label": "red_block"}) is None


# ------------------------------------------------------------------ the fake camera car


def project(px, py, pz):
    """(u, v) of a point in the car frame (x ahead of the axle, y left, z up), None behind the camera."""
    dx, down = px - MOUNT_X, MOUNT_Z - pz
    fwd = dx * math.cos(PITCH) + down * math.sin(PITCH)
    dn = down * math.cos(PITCH) - dx * math.sin(PITCH)
    if fwd < 0.05:
        return None
    return CX - F * py / fwd, CY + F * dn / fwd


def test_the_pinhole_puts_the_taught_standoff_on_the_stop_row():
    assert round(project(FRONT + 0.30, 0.0, 0.0)[1]) == STOP_ROW


class World:
    """camera_01 on the floor and the blocks (x, y, bgr) around it. A timed move turns by w*duration*turn_eff, then
    drives v*duration*drive_eff along the heading. events: {move number (1-based): f(world)} run after that move.
    stale_after: from that many moves on the camera answers no read; frozen: every frame is the same bytes; dark:
    the frames are flat. Each move is recorded with what the camera showed since the previous one."""

    def __init__(self, car=(0.0, 0.0, 0.0), blocks=(), *, turn_eff=0.85, drive_eff=0.9, guard="idle",
                 stale_after=None, frozen=False, dark=False, events=None):
        self.car, self.blocks = car, [tuple(b) for b in blocks]
        self.turn_eff, self.drive_eff, self.guard = turn_eff, drive_eff, guard
        self.stale_after, self.frozen, self.dark = stale_after, frozen, dark
        self.events = dict(events or {})
        self.k = 0
        self.moves, self.estops, self.sightings = [], [], []   # sightings: red blocks seen per snapshot since a move
        self.ctx = None

    def _stale(self):
        return self.stale_after is not None and len(self.moves) >= self.stale_after

    async def read(self, topic, mtype, timeout_ms):
        if topic == GUARD_STATE_TOPIC:
            return SimpleNamespace(message={"data": json.dumps({"mode": self.guard})}, truncated=False)
        if topic == CAMERA_TOPIC:
            if self._stale():
                raise AgenticRosError(COMMAND_EXPIRED, "read", "timed out waiting for a message")
            return SimpleNamespace(message=None, truncated=True, original_size=921600)
        raise AssertionError(f"seek read {topic}")

    async def publish(self, topic, mtype, msg):
        assert topic == GUARD_TIMED_TOPIC, topic
        cmd = json.loads(msg["data"])
        self.moves.append({**cmd, "seen": list(self.sightings)})
        self.sightings = []
        x, y, yaw = self.car
        yaw = math.remainder(yaw + cmd["w"] * cmd["duration_s"] * self.turn_eff, 2 * math.pi)
        step = cmd["v"] * cmd["duration_s"] * self.drive_eff
        self.car = (x + step * math.cos(yaw), y + step * math.sin(yaw), yaw)
        if len(self.moves) in self.events:
            self.events[len(self.moves)](self)
        return True

    async def estop(self):
        self.estops.append(len(self.moves))
        return True

    async def snapshot(self, timeout_ms=10000):
        if self._stale():
            raise AgenticRosError(COMMAND_EXPIRED, "snapshot", "timed out waiting for an image")
        data, red = self.render()
        self.sightings.append(red)
        return Snapshot(CAMERA_TOPIC, 640, 480, "image/png", data)

    def local(self, bx, by):
        x, y, yaw = self.car
        return ((bx - x) * math.cos(yaw) + (by - y) * math.sin(yaw),
                -(bx - x) * math.sin(yaw) + (by - y) * math.cos(yaw))

    def box(self, bx, by):
        fx, fy = self.local(bx, by)
        near = fx - HALF
        corners = [project(near, fy + HALF, 0.0), project(near, fy - HALF, 0.0), project(near, fy, 2 * HALF)]
        if any(c is None for c in corners):
            return None
        u0, u1 = max(0, round(corners[0][0])), min(639, round(corners[1][0]))
        v0, v1 = max(0, round(corners[2][1])), min(479, round(project(near, fy, 0.0)[1]))
        return None if u1 - u0 < 2 or v1 - v0 < 2 else (u0, v0, u1, v1)

    def render(self):
        self.k += 1
        rng = np.random.default_rng(0 if self.frozen else self.k)
        grey = np.full((480, 640), 12, np.uint8) if self.dark else rng.integers(90, 140, (480, 640), dtype=np.uint8)
        img = np.dstack([grey, grey, grey])
        red = 0
        for bx, by, colour in self.blocks:
            box = self.box(bx, by)
            if box is not None:
                cv2.rectangle(img, box[:2], box[2:], colour, -1)
                red += colour == RED
        ok, png = cv2.imencode(".png", img)
        assert ok
        return png.tobytes(), red

    # truth, for the tests only
    def bearing(self, i=0):
        fx, fy = self.local(*self.blocks[i][:2])
        return math.atan2(fy, fx)

    def gap_m(self, i=0):
        """The block's near edge ahead of the car's front."""
        return self.local(*self.blocks[i][:2])[0] - HALF - FRONT


@pytest.fixture
def fast(monkeypatch):
    real = asyncio.sleep

    async def instant(seconds, *args, **kwargs):
        await real(0)

    monkeypatch.setattr(asyncio, "sleep", instant)


@pytest.fixture
def clock(monkeypatch):
    """A virtual clock: every asyncio.sleep advances it at once; seek reads its deadlines from it."""
    real, c = asyncio.sleep, SimpleNamespace(t=1000.0)

    async def advance(seconds, *args, **kwargs):
        c.t += max(0.0, float(seconds))
        await real(0)

    monkeypatch.setattr(asyncio, "sleep", advance)
    monkeypatch.setattr(seek, "time", SimpleNamespace(monotonic=lambda: c.t))
    return c


def context(world, plans):
    ctx = SkillContext(lambda fraction: None, world, attempt_id="1.t1.a1-test", run_id="run-test",
                       publish_plan=plans.append, health=lambda: {"problems": []},
                       beliefs=lambda: {"carried_object": None, "location_id": None}, set_location=lambda loc: None,
                       peer=lambda source: None, set_carried=lambda oid: None)
    world.ctx = ctx
    return ctx


def attempt(root, skill, world, label="red_block"):
    plans = []
    ctx = context(world, plans)
    env = env_of(root)
    out = asyncio.run(registry.table(env)[skill][1](ctx, {"label": label}))
    log = [json.loads(line) for line in
           (env.runs_dir / "run-test" / "1.t1.a1-test.jsonl").read_text(encoding="utf-8").splitlines()]
    seconds = sum(base.plan_seconds(p["steps"]) for p in plans)   # the A4 accounting of what was published
    if plans:
        bound = seek.steps_bound(env, env.view(), skill)
        assert seconds <= bound, f"the published plans take up to {seconds:.1f} s, the bound is {bound:.1f} s"
    return SimpleNamespace(out=out, plans=plans, log=log, ctx=ctx, seconds=seconds)


def error_code(out):
    return (out.error or {}).get("code")


def no_forward(world):
    return all(m["v"] == 0 for m in world.moves)


def sighted(world):
    """Every move of an approach followed a fresh frame that showed exactly one red block."""
    return [m for m in world.moves if not m["seen"] or m["seen"][-1] != 1]


# ------------------------------------------------------------------ search_object (bad cases first)


def test_bad_search_two_blocks_in_view_is_ambiguous_and_nothing_moves(root, fast):
    world = World(blocks=[(1.0, 0.2, RED), (1.0, -0.2, RED)])
    a = attempt(root, "search_object", world)
    assert a.out.status == "failed" and error_code(a.out) == seek.AMBIGUOUS_OBJECT
    assert world.moves == [] and a.out.observations == []


def test_bad_search_only_a_green_block_sweeps_two_commanded_turns_and_never_drives(root, fast):
    world = World(blocks=[(1.0, 0.0, GREEN)])
    a = attempt(root, "search_object", world)
    assert a.out.status == "failed" and error_code(a.out) == seek.OBJECT_NOT_PRESENT
    assert len(world.moves) == 16 and no_forward(world)
    turned = sum(m["w"] * m["duration_s"] for m in world.moves)
    assert turned == pytest.approx(4 * math.pi, rel=0.01)   # commanded: 16 x 45 deg
    assert a.out.result["swept_deg_commanded"] == pytest.approx(720.0)
    assert "commanded, not measured" in a.out.error["message"]
    assert a.out.observations == []


def test_bad_search_a_camera_that_goes_stale_after_a_move_is_uncertain(root, fast):
    world = World(blocks=[(-1.0, 0.0, RED)], stale_after=1)
    a = attempt(root, "search_object", world)
    assert a.out.status == "uncertain" and error_code(a.out) == base.SENSOR_STALE
    assert len(world.moves) == 1 and world.estops   # stopped through the guard


def test_bad_search_a_stale_camera_before_any_move_fails(root, fast):
    world = World(blocks=[(1.0, 0.0, RED)], stale_after=0)
    a = attempt(root, "search_object", world)
    assert a.out.status == "failed" and error_code(a.out) == base.SENSOR_STALE and world.moves == []


def test_bad_search_a_frozen_camera_is_stale(root, fast):
    world = World(blocks=[(-1.0, 0.0, RED)], frozen=True)
    a = attempt(root, "search_object", world)
    assert a.out.status == "uncertain" and error_code(a.out) == base.SENSOR_STALE
    assert "frozen" in a.out.error["message"]


def test_bad_search_a_dark_frame_is_unusable_never_absent(root, fast):
    world = World(blocks=[(-1.0, 0.0, RED)], dark=True)
    a = attempt(root, "search_object", world)
    assert a.out.status == "failed" and error_code(a.out) == base.IMAGE_UNUSABLE and world.moves == []


def test_bad_search_a_car_that_does_not_settle_fails_before_it_moves(root, clock):
    world = World(blocks=[(1.0, 0.0, RED)], guard="timed")
    a = attempt(root, "search_object", world)
    assert a.out.status == "failed" and error_code(a.out) == seek.NOT_STATIONARY and world.moves == []


def test_bad_search_a_manual_override_fails(root, fast):
    world = World(blocks=[(1.0, 0.0, RED)], guard="override")
    a = attempt(root, "search_object", world)
    assert error_code(a.out) == base.MANUAL_OVERRIDE and world.moves == []


def test_search_finds_a_block_behind_the_car_and_centres_it(root, fast):
    world = World(blocks=[(-1.0, 0.0, RED)])
    a = attempt(root, "search_object", world)
    assert a.out.status == "succeeded", a.out
    r = a.out.result
    assert r["found"] is True and r["label"] == "red_block" and abs(r["center_err_px"]) <= 20
    assert abs(world.bearing()) <= LOOK_TOL_RAD   # truth: the block is ahead within the centring tolerance
    assert abs(r["bearing_rad"] - world.bearing()) <= 0.01
    assert no_forward(world)
    assert Path(r["image_ref"].removeprefix("file://")).is_file()
    (obs,) = a.out.observations
    assert obs["kind"] == "object_seen" and obs["label"] == "red_block"
    assert "location_id" not in obs and "area_id" not in obs and "xy_m" not in obs["attrs"]
    assert set(obs["attrs"]) >= {"bearing_rad", "center_err_px", "bottom_row", "image_ref"}
    assert not a.ctx.effect_possible


def test_search_a_block_ahead_is_found_without_moving(root, fast):
    world = World(blocks=[(1.0, 0.01, RED)])
    a = attempt(root, "search_object", world)
    assert a.out.status == "succeeded" and world.moves == []


def test_search_moves_bump_the_camera_epoch(root, fast):
    before = camera_pose.read(root / "runs", "laptop", ROBOT)
    attempt(root, "search_object", World(blocks=[(-1.0, 0.0, RED)]))
    assert camera_pose.read(root / "runs", "laptop", ROBOT) != before


# ------------------------------------------------------------------ approach_object (bad cases first)


def test_bad_approach_nothing_in_view_is_not_present_and_nothing_moves(root, fast):
    world = World(blocks=[(-1.0, 0.0, RED)])
    a = attempt(root, "approach_object", world)
    assert error_code(a.out) == seek.OBJECT_NOT_PRESENT and world.moves == []


def test_bad_approach_two_blocks_in_view_is_ambiguous_and_nothing_moves(root, fast):
    world = World(blocks=[(0.9, 0.15, RED), (0.9, -0.15, RED)])
    a = attempt(root, "approach_object", world)
    assert error_code(a.out) == seek.AMBIGUOUS_OBJECT and world.moves == []


def test_bad_approach_without_a_taught_stop_fails_untaught(tmp_path, fast):
    root = make_root(tmp_path, stop=False)
    world = World(blocks=[(0.9, 0.0, RED)])
    a = attempt(root, "approach_object", world)
    assert error_code(a.out) == seek.APPROACH_UNTAUGHT and world.moves == []


def _remove(world):
    world.blocks = []


def test_bad_approach_a_block_taken_away_stops_the_car_target_lost(root, fast):
    world = World(blocks=[(0.9, 0.05, RED)], events={2: _remove})
    a = attempt(root, "approach_object", world)
    assert a.out.status == "failed" and error_code(a.out) == seek.TARGET_LOST
    assert len(world.moves) == 2 and world.estops == [2]   # stopped at once, nothing sent after
    assert sighted(world) == []


def _second_block(world):
    x, y, yaw = world.car
    world.blocks.append((x + 0.7 * math.cos(yaw + 0.2), y + 0.7 * math.sin(yaw + 0.2), RED))


def test_bad_approach_a_second_block_mid_approach_stops_ambiguous(root, fast):
    world = World(blocks=[(0.9, 0.0, RED)], events={1: _second_block})
    a = attempt(root, "approach_object", world)
    assert error_code(a.out) == seek.AMBIGUOUS_OBJECT and len(world.moves) == 1 and world.estops == [1]


def _lurch(world):
    x, y, yaw = world.car
    world.car = (x + 0.2 * math.cos(yaw), y + 0.2 * math.sin(yaw), yaw)


def test_bad_approach_past_the_stop_is_overshoot(root, fast):
    world = World(blocks=[(0.62, 0.0, RED)], events={1: _lurch})
    a = attempt(root, "approach_object", world)
    assert a.out.status == "failed" and error_code(a.out) == seek.OVERSHOOT and world.estops
    assert world.gap_m() < 0.30


def test_bad_approach_wheels_that_do_not_drive_abort_after_max_steps(root, fast):
    world = World(blocks=[(0.9, 0.0, RED)], drive_eff=0.0)
    a = attempt(root, "approach_object", world)
    assert a.out.status == "failed" and error_code(a.out) == seek.ABORTED and "max_steps 100" in a.out.error["message"]
    assert len(world.moves) == 100 and world.estops == [100]


def test_bad_approach_max_elapsed_aborts(tmp_path, clock):
    root = make_root(tmp_path, replace=(("max_elapsed_s: 150", "max_elapsed_s: 5"),))
    world = World(blocks=[(0.9, 0.0, RED)], drive_eff=0.0)
    start = clock.t
    a = attempt(root, "approach_object", world)
    assert error_code(a.out) == seek.ABORTED and "max_elapsed_s 5" in a.out.error["message"]
    env = env_of(root)
    assert clock.t - start <= seek.elapsed_bound(env, env.view(), "approach_object")


def test_bad_approach_a_camera_that_goes_stale_mid_approach_is_uncertain_and_stops(root, fast):
    world = World(blocks=[(0.9, 0.0, RED)], stale_after=2)
    a = attempt(root, "approach_object", world)
    assert a.out.status == "uncertain" and error_code(a.out) == base.SENSOR_STALE
    assert len(world.moves) == 2 and world.estops == [2]


@pytest.mark.parametrize("start", [(0.0, 0.0, 0.0), (0.0, 0.0, 0.25), (0.0, 0.0, -0.3), (0.2, 0.1, 0.1)])
def test_approach_stops_at_the_taught_standoff(root, fast, start):
    world = World(car=start, blocks=[(0.95, 0.05, RED)])
    a = attempt(root, "approach_object", world)
    assert a.out.status == "succeeded", (a.out, world.moves)
    r = a.out.result
    assert r["reached"] is True and r["label"] == "red_block" and r["stop_row"] == STOP_ROW
    assert STOP_ROW - 8 <= r["bottom_row"] <= STOP_ROW + 8 and abs(r["center_err_px"]) <= 20
    assert abs(world.gap_m() - 0.30) <= 0.02   # truth: the near edge 0.30 m ahead of the front
    assert sighted(world) == []                # no step without a fresh sighting of exactly one block
    assert not a.ctx.effect_possible           # a cancel ends canceled (the instance stops the car)


def test_approach_cancel_mid_way_propagates_with_no_effect(root, fast):
    world = World(blocks=[(0.95, 0.0, RED)])
    plans = []
    ctx = context(world, plans)
    env = env_of(root)

    async def go():
        task = asyncio.ensure_future(registry.table(env)["approach_object"][1](ctx, {"label": "red_block"}))
        while len(world.moves) < 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert len(world.moves) == 2 and not ctx.effect_possible


def test_the_bounds_hold_the_loop_maxima(root):
    env = env_of(root)
    view = env.view()
    for skill in ("search_object", "approach_object"):
        assert 0 < seek.elapsed_bound(env, view, skill) <= seek.steps_bound(env, view, skill)
    # approach: the elapsed cap, one more step and the stop bound it below the step count's bound
    assert seek.elapsed_bound(env, view, "approach_object") < seek.steps_bound(env, view, "approach_object")
    assert seek.elapsed_bound(env, view, "approach_object") >= view.perception.approach_object.max_elapsed_s


def test_seek_never_reads_truth_or_names_a_robot():
    src = (REPO / "hive_agent" / "hive_agent" / "skills" / "seek.py").read_text(encoding="utf-8")
    # the emulator words spelled in two pieces so that this test does not trip check_isolation.sh rules 1 and 3
    for word in ("hive_car_" + "emulator", "emu" + "_ctl", '"truth"', "camera_01", "nav_goal"):
        assert word not in src, word
