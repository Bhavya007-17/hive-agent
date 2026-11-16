"""Tests for hive_car_emulator/world.py, numbered as in TASK_sim.md section 4 (config from sample_config.py)."""
import json
import math
import threading
import time

import pytest

from hive_car_emulator.drive import twist_to_serial
from hive_car_emulator.geometry import compose, polygon_circle_overlap, polygon_inside_rect, polygons_overlap, relative
from hive_car_emulator.scene import Pose2D
from hive_car_emulator.world import ConfigError, World
from sample_config import sample_config

BOUNDARY = (0.0, 0.0, 4.0, 3.0)


def line(linear_x, angular_z=0.0):
    return twist_to_serial(linear_x, angular_z, 0.2032, 0.5, 255).line


def run(world, seconds, dt=0.05, check=None):
    for _ in range(round(seconds / dt)):
        world.step(dt)
        if check is not None:
            check(world)


def prism(world, ident):
    return next(p for p in world.scene().prisms if p.ident == ident)


def gripper_state(world):
    return world.truth()["cars"]["gripper_01"]["gripper"]


def block_spec(ident, x, y, color="blue"):
    return {"id": ident, "label": f"{color}_block", "color": color, "center": [x, y], "yaw": 0.0, "size_m": 0.05,
            "mass_kg": 0.1}


def signed_area(polygon):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, polygon[1:] + polygon[:1]))


# 1 ---------------------------------------------------------------------------------------------------


def test_1_one_line_keeps_lidar_moving_for_5s_and_stop_line_stops_it():
    world = World(sample_config())
    assert world.apply_serial("lidar_01", line(0.3)) == "OK"
    xs = [world.car_pose("lidar_01").x]
    for _ in range(5):
        run(world, 1.0)
        xs.append(world.car_pose("lidar_01").x)
    assert all(b - a > 0.15 for a, b in zip(xs, xs[1:]))  # still driving in second 5, with no new line
    assert world.truth()["cars"]["lidar_01"]["wheel_cmd"] == {"left_pwm": 153, "left_dir": 1, "right_pwm": 153,
                                                              "right_dir": 1}
    assert world.apply_serial("lidar_01", "0,1,0,1\n") == "OK"
    run(world, 5.0)
    car = world.truth()["cars"]["lidar_01"]
    assert abs(car["v_left"]) < 1e-12 and abs(car["v_right"]) < 1e-12
    before = world.car_pose("lidar_01")
    run(world, 2.0)
    after = world.car_pose("lidar_01")
    assert (after.x, after.y, after.yaw) == pytest.approx((before.x, before.y, before.yaw), abs=1e-12)


# 2 ---------------------------------------------------------------------------------------------------


def test_2_pwm_25_never_moves_any_car():
    world = World(sample_config())
    start = {car: world.car_pose(car) for car in world.car_ids}
    assert line(0.05) == "25,1,25,1\n"
    for car in world.car_ids:
        assert world.apply_serial(car, line(0.05)) == "OK"
    run(world, 10.0, dt=0.1)
    for car in world.car_ids:
        assert world.car_pose(car) == start[car]
        truth = world.truth()["cars"][car]
        assert (truth["v_left"], truth["v_right"], truth["blocked"]) == (0.0, 0.0, False)


# 3 ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "car, top, dead, left_gain, right_gain, turn",
    [
        ("lidar_01", 0.45, 40, 1.0, 0.98, -1.0),  # right wheel slower: curves right
        ("camera_01", 0.46, 38, 0.97, 1.0, 1.0),  # left wheel slower: curves left
    ],
)
def test_3_steady_state_speed_matches_model_and_curves_to_slower_side(car, top, dead, left_gain, right_gain, turn):
    world = World(sample_config())
    world.apply_serial(car, line(0.3))
    run(world, 4.0, dt=0.02)
    truth = world.truth()["cars"][car]
    assert truth["v_left"] == pytest.approx(left_gain * top * (153 - dead) / (255 - dead), rel=1e-9)
    assert truth["v_right"] == pytest.approx(right_gain * top * (153 - dead) / (255 - dead), rel=1e-9)
    pose, start = world.car_pose(car), sample_config()["arena"]["start_poses"][car]
    assert math.copysign(1.0, pose.yaw) == turn and abs(pose.yaw) > 0.05
    assert math.copysign(1.0, pose.y - start["y"]) == turn


# 4 ---------------------------------------------------------------------------------------------------

SCENARIOS = {
    "boundary": ("lidar_01", (0.55, 1.5, math.pi)),
    "interior_wall": ("camera_01", (1.8, 2.5, math.pi)),
    "box": ("lidar_01", (2.0, 2.05, 0.0)),
    "cylinder": ("lidar_01", (1.9, 1.0, 0.0)),
    "car": ("lidar_01", (1.8, 1.9, math.pi / 2)),
}


def hits_target(name, world, polygon):
    if name == "boundary":
        return not polygon_inside_rect(polygon, *BOUNDARY)
    if name == "cylinder":
        post = next(c for c in world.scene().cylinders if c.ident == "post_1")
        return polygon_circle_overlap(polygon, post.center, post.radius)
    ident = {"interior_wall": "divider", "box": "crate_1", "car": "camera_01"}[name]
    return polygons_overlap(polygon, prism(world, ident).polygon)


@pytest.mark.parametrize("dt", [0.01, 0.1, 0.25, 0.5])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_4_car_stops_before_solids_and_never_tunnels(name, dt):
    car, start = SCENARIOS[name]
    world = World(sample_config())
    world.set_pose(car, *start)
    world.apply_serial(car, line(0.5))  # full PWM: the longest sub-steps
    for _ in range(round(3.0 / dt)):
        world.step(dt)
        body = prism(world, car).polygon
        assert polygon_inside_rect(body, *BOUNDARY)
        assert not hits_target(name, world, body)
    truth = world.truth()["cars"][car]
    assert truth["blocked"] is True and (truth["v_left"], truth["v_right"]) == (0.0, 0.0)
    yaw = world.car_pose(car).yaw
    ahead = tuple((x + 0.006 * math.cos(yaw), y + 0.006 * math.sin(yaw)) for x, y in body)
    assert hits_target(name, world, ahead)  # stopped within 6 mm of the solid, not far before it
    if name == "car":
        assert world.car_pose("camera_01") == Pose2D(1.8, 2.5, 0.0)
        assert world.truth()["cars"]["camera_01"]["blocked"] is False


# 5 ---------------------------------------------------------------------------------------------------


def test_5_block_in_front_is_pushed_along():
    world = World(sample_config())
    world.place_block(block_spec("blue_block_1", 1.0, 0.55))
    world.apply_serial("gripper_01", line(0.3))

    def apart(w):
        assert not polygons_overlap(prism(w, "gripper_01").polygon, prism(w, "blue_block_1").polygon)

    run(world, 4.0, check=apart)
    truth = world.truth()
    block = truth["blocks"]["blue_block_1"]
    assert block["x"] > 1.4 and truth["cars"]["gripper_01"]["blocked"] is False
    rel = relative(world.car_pose("gripper_01"), Pose2D(block["x"], block["y"], block["yaw"]))
    assert 0.155 < rel.x < 0.17 and abs(rel.y) < 0.11  # still just ahead of the bumper


@pytest.mark.parametrize("against", ["wall", "block"])
def test_5_block_pushed_against_wall_or_block_blocks_the_car(against):
    world = World(sample_config())
    world.set_pose("gripper_01", 0.55, 0.55, -math.pi / 2)  # facing south, bumper at y = 0.42
    world.place_block(block_spec("blue_block_1", 0.55, 0.30))
    if against == "block":
        world.place_block(block_spec("green_block_1", 0.55, 0.12, color="green"))
    world.apply_serial("gripper_01", line(0.3))
    run(world, 3.0, check=lambda w: polygon_inside_rect(prism(w, "blue_block_1").polygon, *BOUNDARY) or pytest.fail())
    truth = world.truth()
    assert truth["cars"]["gripper_01"]["blocked"] is True
    if against == "block":
        assert (truth["blocks"]["green_block_1"]["x"], truth["blocks"]["green_block_1"]["y"]) == (0.55, 0.12)
    else:
        assert min(y for _, y in prism(world, "blue_block_1").polygon) < 0.006


# 6 ---------------------------------------------------------------------------------------------------


def test_6_gripper_holds_after_actuation_carries_block_and_releases_it():
    world = World(sample_config())
    world.place_block(block_spec("blue_block_1", 0.72, 0.55))  # gripper_01's jaw-region centre (0.17, 0)
    world.command_gripper("gripper_01", False)
    run(world, 0.39, dt=0.13)
    assert gripper_state(world) == {"open": True, "target_open": False, "holding": None}  # not before 0.4 s
    world.step(0.13)
    assert gripper_state(world) == {"open": False, "target_open": False, "holding": "blue_block_1"}
    world.command_gripper("gripper_01", False)  # re-sending the current state changes nothing
    world.apply_serial("gripper_01", line(0.2, 0.5))
    run(world, 2.0)
    car = world.car_pose("gripper_01")
    block = world.truth()["blocks"]["blue_block_1"]
    expected = compose(car, Pose2D(0.17, 0.0, 0.0))
    assert (block["x"], block["y"], block["yaw"]) == pytest.approx((expected.x, expected.y, car.yaw), abs=1e-9)
    assert car.yaw > 0.5 and block["held_by"] == "gripper_01"  # moved and rotated with the car
    world.apply_serial("gripper_01", "0,1,0,1\n")
    world.command_gripper("gripper_01", True)
    run(world, 0.4, dt=0.1)
    assert gripper_state(world) == {"open": True, "target_open": True, "holding": None}
    released = world.truth()["blocks"]["blue_block_1"]
    assert released["held_by"] is None
    world.apply_serial("gripper_01", line(-0.3))
    run(world, 2.0)
    assert world.truth()["blocks"]["blue_block_1"] == released  # stays where it is
    assert math.dist((world.car_pose("gripper_01").x, world.car_pose("gripper_01").y), (car.x, car.y)) > 0.3


def test_6_closing_on_nothing_holds_nothing_newer_command_wins_lidar_refused():
    world = World(sample_config())
    world.place_block(block_spec("far_block", 0.79, 0.55))  # car frame x = 0.24: outside the jaws
    world.command_gripper("gripper_01", False)
    world.step(0.2)
    world.command_gripper("gripper_01", True)  # replaces the pending close
    run(world, 1.0, dt=0.1)
    assert gripper_state(world) == {"open": True, "target_open": True, "holding": None}
    world.command_gripper("gripper_01", False)
    run(world, 0.5, dt=0.1)
    assert gripper_state(world) == {"open": False, "target_open": False, "holding": None}
    with pytest.raises(ValueError, match="no gripper"):
        world.command_gripper("lidar_01", False)


def test_6_closing_holds_the_block_nearest_the_jaw_centre():
    world = World(sample_config())
    world.place_block(block_spec("near_block", 0.71, 0.526))  # car frame (0.16, -0.024): 0.026 from the centre
    world.place_block(block_spec("off_block", 0.72, 0.58))  # car frame (0.17, 0.03): 0.030 from the centre
    world.command_gripper("gripper_01", False)
    run(world, 0.4, dt=0.1)
    assert gripper_state(world)["holding"] == "near_block"


# 7 ---------------------------------------------------------------------------------------------------


def car_facts(config, car):
    return next(c["facts"] for c in config["cars"] if c["id"] == car)


@pytest.mark.parametrize("how", ["null", "missing"])
@pytest.mark.parametrize(
    "car, key",
    [
        ("lidar_01", "drive.pwm_start"),
        ("camera_01", "body.width_m"),
        ("lidar_01", "lidar.mount_yaw_rad"),
        ("camera_01", "camera.mount_z_m"),
        ("gripper_01", "gripper.actuation_s"),
    ],
)
def test_7_null_or_missing_fact_raises_config_error_naming_car_and_key(car, key, how):
    config = sample_config()
    if how == "null":
        car_facts(config, car)[key] = {"value": None, "evidence": "unknown", "source": None, "note": None}
    else:
        del car_facts(config, car)[key]
    with pytest.raises(ConfigError) as excinfo:
        World(config)
    assert car in str(excinfo.value) and key in str(excinfo.value)


def test_7_start_pose_missing_or_overlapping_and_lazy_fact_reads():
    config = sample_config()
    del config["arena"]["start_poses"]["gripper_01"]
    with pytest.raises(ConfigError, match="gripper_01"):
        World(config)
    config = sample_config()
    config["arena"]["start_poses"]["lidar_01"] = {"x": 2.6, "y": 2.05, "yaw": 0.0}  # inside crate_1
    with pytest.raises(ConfigError, match="lidar_01.*crate_1"):
        World(config)
    config = sample_config()
    car_facts(config, "lidar_01")["drive.cmd_topic"]["value"] = None  # not needed by the physics
    world = World(config)
    assert world.fact("camera_01", "drive.cmd_topic") == "/cmd_vel"
    with pytest.raises(ConfigError, match="lidar_01.*drive.cmd_topic"):
        world.fact("lidar_01", "drive.cmd_topic")
    assert [world.has("lidar_01", f) for f in ("lidar", "camera", "gripper")] == [True, False, False]
    assert [world.has("gripper_01", f) for f in ("lidar", "camera", "gripper")] == [False, False, True]


# 8 ---------------------------------------------------------------------------------------------------


def test_8_control_mutations_refusals_and_reset():
    world = World(sample_config())
    initial_truth, initial_scene = world.truth(), world.scene()
    box = {"id": "box_2", "shape": "box", "center": [3.0, 0.5], "size": [0.2, 0.2], "yaw": 0.3, "height_m": 0.2}
    world.add_obstacle(box)
    world.add_obstacle({"id": "post_2", "shape": "cylinder", "center": [3.5, 1.0], "radius_m": 0.05, "height_m": 0.2})
    assert world.truth()["obstacles"] == ["crate_1", "post_1", "box_2", "post_2"]
    refused = [
        box,  # duplicate id
        {**box, "id": "lidar_01"},  # a car's id
        {**box, "id": "box_3", "shape": "sphere"},
        {**{k: v for k, v in box.items() if k != "size"}, "id": "box_3"},
        {**box, "id": "box_3", "center": [0.55, 1.5]},  # overlaps a car
        {**box, "id": "box_3", "center": [1.2, 2.5]},  # overlaps a wall
        {**box, "id": "box_3", "center": [2.6, 2.05]},  # overlaps an obstacle
        {**box, "id": "box_3", "center": [3.4, 2.4]},  # overlaps a block
        {**box, "id": "box_3", "center": [3.95, 1.0]},  # crosses the boundary
    ]
    for spec in refused:
        with pytest.raises(ValueError):
            world.add_obstacle(spec)
    with pytest.raises(KeyError):
        world.remove_obstacle("nope")
    world.remove_obstacle("crate_1")
    assert "crate_1" not in world.truth()["obstacles"]

    world.place_block(block_spec("blue_block_1", 0.72, 0.55))
    for spec in (block_spec("blue_block_1", 3.0, 1.5), block_spec("b2", 3.0, 1.5, color="purple"),
                 block_spec("b3", 0.55, 0.55)):
        with pytest.raises(ValueError):
            world.place_block(spec)
    with pytest.raises(KeyError):
        world.remove_block("nope")
    world.command_gripper("gripper_01", False)
    run(world, 0.4, dt=0.1)
    assert gripper_state(world)["holding"] == "blue_block_1"
    world.remove_block("blue_block_1")  # held: released first
    assert gripper_state(world)["holding"] is None and "blue_block_1" not in world.truth()["blocks"]

    world.apply_serial("lidar_01", line(0.3))
    run(world, 1.0)
    moved = world.car_pose("lidar_01")
    with pytest.raises(ValueError, match="gripper_01"):
        world.set_pose("lidar_01", 0.55, 0.55, 0.0)
    assert world.car_pose("lidar_01") == moved
    world.set_pose("lidar_01", 0.55, 1.5, 0.0)
    truth = world.truth()["cars"]["lidar_01"]
    assert (truth["v_left"], truth["v_right"], truth["wheel_cmd"]["left_pwm"]) == (0.0, 0.0, 153)
    world.step(0.1)
    assert world.car_pose("lidar_01").x > 0.55  # the held command drives it again

    world.reset()
    assert world.truth() == initial_truth
    assert world.scene() == initial_scene


# 9 ---------------------------------------------------------------------------------------------------


def test_9_truth_is_json_and_matches_schema_scene_has_expected_counter_clockwise_solids():
    world = World(sample_config())
    world.apply_serial("camera_01", line(0.2, 0.3))
    world.step(0.5)
    truth = world.truth()
    assert json.loads(json.dumps(truth)) == truth
    assert set(truth) == {"schema", "t", "cars", "blocks", "obstacles"}
    assert truth["schema"] == "hive.emulator-truth.v1" and truth["t"] == 0.5
    for car in truth["cars"].values():
        assert set(car) == {"x", "y", "yaw", "v_left", "v_right", "blocked", "wheel_cmd", "gripper"}
        assert set(car["wheel_cmd"]) == {"left_pwm", "left_dir", "right_pwm", "right_dir"}
    assert truth["cars"]["lidar_01"]["gripper"] is None
    assert truth["cars"]["gripper_01"]["gripper"] == {"open": True, "target_open": True, "holding": None}
    assert truth["blocks"] == {"red_block_1": {"x": 3.4, "y": 2.4, "yaw": 0.0, "held_by": None, "label": "red_block",
                                               "color": "red"}}
    assert truth["obstacles"] == ["crate_1", "post_1"]

    scene = world.scene()
    assert scene.boundary == BOUNDARY
    assert {(p.kind, p.ident) for p in scene.prisms} == {
        ("wall", "boundary_south"), ("wall", "boundary_north"), ("wall", "boundary_west"), ("wall", "boundary_east"),
        ("wall", "divider"), ("obstacle", "crate_1"), ("block", "red_block_1"),
        ("car", "camera_01"), ("car", "lidar_01"), ("car", "gripper_01"),
    }
    assert all(signed_area(p.polygon) > 0 for p in scene.prisms)
    cylinders = [(c.kind, c.ident, c.center, c.radius) for c in scene.cylinders]
    assert cylinders == [("obstacle", "post_1", (2.4, 1.0), 0.06)]
    south = prism(world, "boundary_south")
    assert (min(y for _, y in south.polygon), max(y for _, y in south.polygon), south.z1) == (-0.02, 0.0, 0.30)
    assert (prism(world, "red_block_1").z1, prism(world, "red_block_1").rgb) == (0.05, (215, 30, 35))
    assert (prism(world, "lidar_01").z1, prism(world, "lidar_01").rgb) == (0.14, (50, 55, 90))
    assert prism(world, "crate_1").rgb == (150, 110, 70)

    assert world.lidar_pose("lidar_01") == Pose2D(0.55, 1.5, math.pi)
    cam = world.car_pose("camera_01")
    assert world.camera_pose("camera_01") == pytest.approx(
        (cam.x + 0.1 * math.cos(cam.yaw), cam.y + 0.1 * math.sin(cam.yaw), 0.12, cam.yaw, math.radians(12.0)))
    with pytest.raises(ValueError):
        world.lidar_pose("camera_01")
    with pytest.raises(ValueError):
        world.camera_pose("lidar_01")
    for dt in (0.0, -0.1):
        with pytest.raises(ValueError):
            world.step(dt)


# 10 --------------------------------------------------------------------------------------------------


def test_10_threads_smoke():
    world = World(sample_config())
    errors, stop = [], threading.Event()
    lines = [line(0.3), line(-0.2, 0.5), "0,1,0,1\n", "garbage"]

    def looping(action):
        def loop():
            try:
                while not stop.is_set():
                    action()
            except Exception as exc:  # any exception fails the test below
                errors.append(exc)
        return threading.Thread(target=loop)

    threads = [
        looping(lambda: world.step(0.01)),
        looping(lambda: [world.apply_serial(c, lines[int(time.monotonic() * 100) % 4]) for c in world.car_ids]),
        looping(world.truth),
        looping(world.scene),
        looping(lambda: world.command_gripper("gripper_01", int(time.monotonic() * 10) % 2 == 0)),
    ]
    for thread in threads:
        thread.start()
    time.sleep(1.0)
    stop.set()
    for thread in threads:
        thread.join(timeout=10)
    assert errors == []
    assert world.truth()["t"] > 0
