"""A11 step 5: image pairs from emulator renders, judged by the pick's own camera witness (pickplace.floor_blobs,
pickplace.held_verdict, pickplace.pick_outcome).

The emulated camera_01 looks at the emulated gripper_01 grasping red_block_1 on the laptop arena (the World of
emulator_config.build, no ROS, no agent). A pair is the frame before the grasp (the object's spot, the car on its
pre-grasp pose) and the frame after the back-off. The floor homography is fitted from yellow marker blocks rendered
one at a time at typed centres and removed before any pair (no marks during a trial). Bad cases first: slipped
(the jaws let go before the back-off, so the block stays at its spot) is failed grasp_missed, occluded (a board
between the camera and the jaw) is uncertain GRASP_UNCONFIRMED; then held is succeeded. Emulator truth only sets
the trial up, stands in for the tracked pose, and checks the verdict against what happened."""
import math
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import pytest

import emulator_config
from hive_agent.skills import floor, pickplace as pp, vision
from hive_agent.teach import store
from hive_car_emulator.camera import CameraParams, CameraPose, render
from hive_car_emulator.world import World

REPO = Path(__file__).resolve().parents[2]
CAMERA, GRIPPER, BLOCK, LABEL, AREA = "camera_01", "gripper_01", "red_block_1", "red_block", "pickup_zone"
MARKS = [(2.6, 2.75), (2.9, 2.3), (3.2, 2.85), (3.5, 2.05), (3.7, 2.6), (3.1, 2.0), (3.8, 2.25)]
BOARD = {"id": "board", "shape": "box", "center": [3.0, 2.4], "size": [0.04, 0.9], "yaw": 0.0, "height_m": 0.3}


@pytest.fixture(scope="module")
def config():
    return emulator_config.build(REPO)


@pytest.fixture(scope="module")
def view():
    return store.load_view(REPO, "laptop")


def camera_params(world):
    return CameraParams.from_facts({f"camera.{f.name}": world.fact(CAMERA, f"camera.{f.name}")
                                    for f in fields(CameraParams)})


def snapshot(world, params, rng):
    """camera_01's frame as a peer snapshot carries it: rendered rgb8, PNG bytes, decoded to BGR."""
    rgb = render(world.scene().without(CAMERA), CameraPose(*world.camera_pose(CAMERA)), params, rng)
    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return cv2.imdecode(png, cv2.IMREAD_COLOR)


@pytest.fixture(scope="module")
def h(config, view):
    """The floor homography of camera_01 from the marks, each rendered alone; every mark is removed again."""
    world = World(config)
    params, rng, policy = camera_params(world), np.random.default_rng(7), view.perception.floor
    kernel = view.perception.inspect_area.morph_kernel_px
    px = []
    for k, (x, y) in enumerate(MARKS):
        world.place_block({"id": f"mark_{k}", "label": "mark", "color": "yellow", "center": [x, y], "yaw": 0.0,
                           "size_m": 0.05, "mass_kg": 0.05})
        bgr = snapshot(world, params, rng)
        height, width = bgr.shape[:2]
        blobs = vision.find_blobs(bgr, [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)],
                                  policy.mark_profile.to_profile(), kernel_px=kernel,
                                  min_blob_px=policy.min_mark_px)
        assert len(blobs) == 1, (k, blobs)
        px.append(blobs[0].contact_px)
        world.remove_block(f"mark_{k}")
    assert set(world.truth()["blocks"]) == {BLOCK}
    fitted = floor.fit(px, MARKS)
    assert fitted.rms_px <= policy.max_reprojection_px, fitted.rms_px
    return fitted.h


def grasp(config, view, h, *, let_go=False, board=False):
    """(the pick's outcome, emulator truth after it) of one emulated grasp of BLOCK, judged from its image pair."""
    world = World(config)
    assert not [b for b in world.truth()["blocks"].values() if b["label"] == "mark"]
    params, rng = camera_params(world), np.random.default_rng(11)
    inspect, pick = view.perception.inspect_area, view.perception.pick
    area = view.teach.areas[AREA][CAMERA].polygon_px
    jaw_c = (world.fact(GRIPPER, "gripper.jaw_x_min_m") + world.fact(GRIPPER, "gripper.jaw_x_max_m")) / 2
    seen = pp.floor_blobs(snapshot(world, params, rng), h, inspect, LABEL, area, polygon=area)
    assert len(seen) == 1, seen
    (px, spot), = seen
    sides = pp.approach_sides(h, px, params.height, spot, jaw_c + pick.standoff_m, jaw_c + pick.backoff_m)
    (pre, back), _ = sides
    d = (math.cos(pre[2]), math.sin(pre[2]))
    at = (spot[0] - jaw_c * d[0], spot[1] - jaw_c * d[1], pre[2])  # the jaw centre on the spot
    world.set_pose(GRIPPER, *pre)
    before = pp.floor_blobs(snapshot(world, params, rng), h, inspect, LABEL, area, polygon=area)
    assert len(before) == 1 and pp._dist(before[0][1], spot) <= pick.jaw_radius_m, before
    spot = before[0][1]
    world.set_pose(GRIPPER, *at)
    world.command_gripper(GRIPPER, False)
    world.step(world.fact(GRIPPER, "gripper.actuation_s") + 0.1)
    assert world.truth()["cars"][GRIPPER]["gripper"]["holding"] == BLOCK
    if let_go:
        world.command_gripper(GRIPPER, True)
        world.step(world.fact(GRIPPER, "gripper.actuation_s") + 0.1)
    world.set_pose(GRIPPER, *back)
    if board:
        world.add_obstacle(BOARD)
    after = pp.floor_blobs(snapshot(world, params, rng), h, inspect, LABEL, area)
    here = world.car_pose(GRIPPER)  # emulator truth stands in for the tracked pose
    back_m = math.hypot(here.x - at[0], here.y - at[1])
    jaw = pp._jaw((here.x, here.y, here.yaw), jaw_c)
    verdict, why = pp.held_verdict([xy for _, xy in after if xy is not None], jaw, spot, back_m, pick.backoff_m,
                                   pick.jaw_radius_m)
    return pp.pick_outcome(verdict, why, BLOCK, AREA), world.truth()


def test_the_floor_homography_maps_the_block_to_its_centre(config, view, h):
    """H of red_block_1's contact pixel lands on its centre (the marks are typed at their centres)."""
    world = World(config)
    seen = pp.floor_blobs(snapshot(world, camera_params(world), np.random.default_rng(3)), h,
                          view.perception.inspect_area, LABEL, view.teach.areas[AREA][CAMERA].polygon_px)
    truth = world.truth()["blocks"][BLOCK]
    assert len(seen) == 1 and pp._dist(seen[0][1], (truth["x"], truth["y"])) < 0.02, seen


def test_slipped_is_failed_grasp_missed(config, view, h):
    out, truth = grasp(config, view, h, let_go=True)
    assert truth["blocks"][BLOCK]["held_by"] is None
    assert (out.status, out.error["code"]) == ("failed", pp.GRASP_MISSED), out
    assert "still at the object's spot" in out.error["message"]


def test_occluded_is_uncertain_never_held(config, view, h):
    out, truth = grasp(config, view, h, board=True)
    assert truth["blocks"][BLOCK]["held_by"] == GRIPPER  # held in truth, but no camera witness
    assert (out.status, out.error["code"]) == ("uncertain", pp.GRASP_UNCONFIRMED), out
    assert "occluded" in out.error["message"]


def test_held_is_succeeded(config, view, h):
    out, truth = grasp(config, view, h)
    assert truth["blocks"][BLOCK]["held_by"] == GRIPPER
    assert out.status == "succeeded" and out.result == {"object_id": BLOCK, "held": True, "location_id": AREA}, out
