"""Tests for the control channel without DDS (COMMON2 contract 4).

hive_car_emulator/control.py: handle_request for every op and every refusal, handle_message (JSON, repeated
request ids), the truth object. A real World (sample_config.py) and a real FaultRegistry stand behind a
small fake of the ROS-side hooks, which records what the control channel asked the ROS layer to do.

Refusals first: every bad request is shown REJECTED (ok: false, an error that says what to fix, nothing
changed) before the good requests are checked.
"""
import json
import math
import os
import time

import pytest

from hive_car_emulator.control import (
    FAULT_ARGUMENTS,
    OPS,
    QOS_DEPTH,
    REPLY_TOPIC,
    REQUEST_TOPIC,
    TRUTH_HZ,
    TRUTH_TOPIC,
    ReplyCache,
    handle_message,
    handle_request,
    truth,
)
from hive_car_emulator.faults import FAULT_NAMES, FaultRegistry
from hive_car_emulator.world import World
from sample_config import sample_config

CAMERA, LIDAR, GRIPPER = "camera_01", "lidar_01", "gripper_01"
FREE_BOX = {"id": "box_9", "shape": "box", "center": [3.5, 0.5], "size": [0.2, 0.2], "yaw": 0.0, "height_m": 0.2}
FREE_BLOCK = {"id": "blue_block_9", "label": "blue_block", "color": "blue", "center": [3.0, 0.3], "yaw": 0.0,
              "size_m": 0.05, "mass_kg": 0.1}


class FakeEmulator:
    """A real World and FaultRegistry; the ROS-side hooks only record their calls."""

    def __init__(self, config=None):
        self.world = World(sample_config() if config is None else config)
        self.faults = FaultRegistry()
        self.calls = []

    def reset_cars(self):
        self.calls.append(("reset_cars",))

    def fault_started(self, fault):
        self.calls.append(("fault_started", fault.name, fault.car))

    def faults_ended(self, faults):
        self.calls.append(("faults_ended", tuple((f.name, f.car) for f in faults)))

    def bridges(self):
        return {car: {"alive": True, "commands": 0} for car in self.world.car_ids}

    def lidar_motors(self):
        return {car: True for car in self.world.car_ids if self.world.has(car, "lidar")}


def ask(emulator, op, **arguments):
    return handle_request(emulator, {"id": "req-1", "op": op, **arguments})


def result_of(reply):
    assert reply["ok"] is True, reply
    assert set(reply) == {"id", "ok", "result"}
    return reply["result"]


def state(emulator):
    return emulator.world.truth(), emulator.faults.snapshot(0.0), list(emulator.calls)


# ---------------------------------------------------------------- refusals

REFUSED = [
    pytest.param({"op": "ping"}, "request 'id' must be a non-empty string", id="id_missing"),
    pytest.param({"id": 5, "op": "ping"}, "request 'id' must be a non-empty string", id="id_not_str"),
    pytest.param({"id": "", "op": "ping"}, "request 'id' must be a non-empty string", id="id_empty"),
    pytest.param({"id": "r"}, "unknown op None", id="op_missing"),
    pytest.param({"id": "r", "op": "jump"}, "unknown op 'jump'", id="op_unknown"),
    pytest.param({"id": "r", "op": ["ping"]}, "unknown op ['ping']", id="op_unhashable"),
    pytest.param({"id": "r", "op": "ping", "car": LIDAR}, "op 'ping' takes no argument 'car'", id="ping_extra"),
    pytest.param({"id": "r", "op": "truth", "full": True}, "op 'truth' takes no argument 'full'", id="truth_extra"),
    pytest.param({"id": "r", "op": "reset", "hard": 1}, "op 'reset' takes no argument 'hard'", id="reset_extra"),
    pytest.param({"id": "r", "op": "clear_faults", "name": "x"}, "op 'clear_faults' takes no argument 'name'",
                 id="clear_extra"),
    pytest.param({"id": "r", "op": "add_obstacle"}, "op 'add_obstacle' needs argument 'obstacle'",
                 id="add_obstacle_missing"),
    pytest.param({"id": "r", "op": "add_obstacle", "obstacle": "crate"}, "obstacle must be a mapping",
                 id="add_obstacle_not_mapping"),
    pytest.param({"id": "r", "op": "add_obstacle", "obstacle": {**FREE_BOX, "shape": ["box"]}},
                 "add_obstacle refused", id="add_obstacle_unhashable_shape"),
    pytest.param({"id": "r", "op": "add_obstacle", "obstacle": {**FREE_BOX, "center": [0.55, 1.5]}},
                 "would overlap car 'lidar_01'", id="add_obstacle_on_car"),
    pytest.param({"id": "r", "op": "add_obstacle", "obstacle": {**FREE_BOX, "id": "crate_1"}},
                 "'crate_1' is already used", id="add_obstacle_duplicate"),
    pytest.param({"id": "r", "op": "add_obstacle", "obstacle": {**FREE_BOX, "size": [0.2, -1]}},
                 "size must be > 0", id="add_obstacle_bad_size"),
    pytest.param({"id": "r", "op": "remove_obstacle", "obstacle_id": "crate_9"}, "unknown obstacle id 'crate_9'",
                 id="remove_obstacle_unknown"),
    pytest.param({"id": "crate_1", "op": "remove_obstacle"},
                 "needs argument 'obstacle_id' (the request's own 'id' is the request id)",
                 id="remove_obstacle_id_is_the_request_id"),
    pytest.param({"id": "r", "op": "remove_obstacle", "obstacle_id": 3}, "obstacle_id must be a string",
                 id="remove_obstacle_not_str"),
    pytest.param({"id": "r", "op": "place_block", "block": {**FREE_BLOCK, "color": "purple"}},
                 "color must be one of", id="place_block_bad_color"),
    pytest.param({"id": "r", "op": "place_block", "block": {**FREE_BLOCK, "center": [2.4, 1.0]}},
                 "would overlap obstacle 'post_1'", id="place_block_on_obstacle"),
    pytest.param({"id": "r", "op": "place_block", "block": [1, 2]}, "block must be a mapping",
                 id="place_block_not_mapping"),
    pytest.param({"id": "r", "op": "remove_block", "block_id": "red_block_9"}, "unknown block id 'red_block_9'",
                 id="remove_block_unknown"),
    pytest.param({"id": "red_block_1", "op": "remove_block"}, "needs argument 'block_id'",
                 id="remove_block_id_is_the_request_id"),
    pytest.param({"id": "r", "op": "set_pose", "car": "tank_07", "x": 1.0, "y": 1.0, "yaw": 0.0},
                 "unknown car id 'tank_07'", id="set_pose_unknown_car"),
    pytest.param({"id": "r", "op": "set_pose", "car": LIDAR, "x": 1.0, "y": 1.0}, "needs argument 'yaw'",
                 id="set_pose_missing_yaw"),
    pytest.param({"id": "r", "op": "set_pose", "car": LIDAR, "x": math.nan, "y": 1.0, "yaw": 0.0},
                 "x must be a finite number", id="set_pose_nan"),
    pytest.param({"id": "r", "op": "set_pose", "car": LIDAR, "x": "2", "y": 1.0, "yaw": 0.0},
                 "x must be a finite number", id="set_pose_str"),
    pytest.param({"id": "r", "op": "set_pose", "car": LIDAR, "x": True, "y": 1.0, "yaw": 0.0},
                 "x must be a finite number", id="set_pose_bool"),
    pytest.param({"id": "r", "op": "set_pose", "car": LIDAR, "x": 2.4, "y": 1.0, "yaw": 0.0},
                 "overlaps obstacle 'post_1'", id="set_pose_into_obstacle"),
    pytest.param({"id": "r", "op": "set_pose", "car": LIDAR, "x": 3.95, "y": 1.0, "yaw": 0.0},
                 "overlaps the outside of the arena boundary", id="set_pose_outside"),
    pytest.param({"id": "r", "op": "fault"}, "op 'fault' needs argument 'name'", id="fault_no_name"),
    pytest.param({"id": "r", "op": "fault", "name": "brownout"}, "unknown fault 'brownout'", id="fault_unknown"),
    pytest.param({"id": "r", "op": "fault", "name": "scan_stale"}, "fault 'scan_stale' needs argument 'duration_s'",
                 id="scan_stale_no_duration"),
    pytest.param({"id": "r", "op": "fault", "name": "scan_stale", "duration_s": 2, "car": CAMERA},
                 "car 'camera_01' has no lidar", id="scan_stale_car_without_lidar"),
    pytest.param({"id": "r", "op": "fault", "name": "scan_stale", "duration_s": 2, "car": "tank_07"},
                 "unknown car 'tank_07'", id="scan_stale_unknown_car"),
    pytest.param({"id": "r", "op": "fault", "name": "scan_stale", "duration_s": 2, "outbound": True},
                 "fault 'scan_stale' takes no argument 'outbound'", id="scan_stale_outbound"),
    pytest.param({"id": "r", "op": "fault", "name": "camera_blackout", "duration_s": 2, "car": GRIPPER},
                 "car 'gripper_01' has no camera", id="blackout_car_without_camera"),
    pytest.param({"id": "r", "op": "fault", "name": "camera_blackout", "duration_s": -2},
                 "duration_s must be a finite number > 0", id="blackout_negative_duration"),
    pytest.param({"id": "r", "op": "fault", "name": "gripper_stuck", "duration_s": 2, "car": CAMERA},
                 "car 'camera_01' has no gripper", id="gripper_stuck_car_without_gripper"),
    pytest.param({"id": "r", "op": "fault", "name": "gripper_stuck", "car": GRIPPER},
                 "fault 'gripper_stuck' needs argument 'duration_s'", id="gripper_stuck_no_duration"),
    pytest.param({"id": "r", "op": "fault", "name": "gripper_stuck", "duration_s": 2, "twist": {}},
                 "fault 'gripper_stuck' takes no argument 'twist'", id="gripper_stuck_twist"),
    pytest.param({"id": "r", "op": "fault", "name": "link_drop", "duration_s": 2},
                 "fault 'link_drop' needs argument 'car'", id="link_drop_no_car"),
    pytest.param({"id": "r", "op": "fault", "name": "link_drop", "car": LIDAR},
                 "fault 'link_drop' needs argument 'duration_s'", id="link_drop_no_duration"),
    pytest.param({"id": "r", "op": "fault", "name": "link_drop", "car": LIDAR, "duration_s": 0},
                 "duration_s must be a finite number > 0", id="link_drop_zero_duration"),
    pytest.param({"id": "r", "op": "fault", "name": "link_drop", "car": LIDAR, "duration_s": math.inf},
                 "duration_s must be a finite number > 0", id="link_drop_inf_duration"),
    pytest.param({"id": "r", "op": "fault", "name": "link_drop", "car": LIDAR, "duration_s": 2, "outbound": "yes"},
                 "outbound must be true or false", id="link_drop_outbound_str"),
    pytest.param({"id": "r", "op": "fault", "name": "link_drop", "car": LIDAR, "duration_s": 2,
                  "twist": {"linear_x": 0.3, "angular_z": 0.0}},
                 "fault 'link_drop' takes no argument 'twist'", id="link_drop_twist"),
    pytest.param({"id": "r", "op": "fault", "name": "manual_publisher"}, "fault 'manual_publisher' needs argument 'car'",
                 id="manual_no_car"),
    pytest.param({"id": "r", "op": "fault", "name": "manual_publisher", "car": LIDAR, "twist": {"linear_x": 0.3}},
                 "twist must be", id="manual_twist_missing_key"),
    pytest.param({"id": "r", "op": "fault", "name": "manual_publisher", "car": LIDAR,
                  "twist": {"linear_x": 0.3, "angular_z": 0.0, "linear_y": 1.0}}, "twist must be",
                 id="manual_twist_extra_key"),
    pytest.param({"id": "r", "op": "fault", "name": "manual_publisher", "car": LIDAR,
                  "twist": {"linear_x": math.nan, "angular_z": 0.0}}, "twist must be", id="manual_twist_nan"),
    pytest.param({"id": "r", "op": "fault", "name": "manual_publisher", "car": LIDAR, "twist": [0.3, 0.0]},
                 "twist must be", id="manual_twist_list"),
    pytest.param({"id": "r", "op": "fault", "name": "manual_publisher", "car": LIDAR, "duration_s": "1"},
                 "duration_s must be a finite number > 0", id="manual_duration_str"),
]


@pytest.mark.parametrize("request_, expect", REFUSED)
def test_bad_request_is_refused_and_changes_nothing(request_, expect):
    emulator = FakeEmulator()
    before = state(emulator)
    reply = handle_request(emulator, request_)
    print("REJECTED:", reply.get("error"))
    assert reply["ok"] is False, reply
    assert set(reply) == {"id", "ok", "error"}
    assert expect in reply["error"], reply["error"]
    rid = request_.get("id")
    assert reply["id"] == (rid if isinstance(rid, str) else None)
    assert state(emulator) == before


def test_request_that_is_not_a_mapping_is_refused():
    reply = handle_request(FakeEmulator(), ["ping"])
    print("REJECTED:", reply["error"])
    assert reply == {"id": None, "ok": False, "error": reply["error"]}
    assert "must be a JSON object" in reply["error"]


def test_scan_stale_without_car_is_refused_when_no_car_has_a_lidar():
    config = sample_config()
    config = {**config, "cars": [car for car in config["cars"] if car["id"] != LIDAR]}
    reply = ask(FakeEmulator(config), "fault", name="scan_stale", duration_s=1.0)
    print("REJECTED:", reply["error"])
    assert reply["ok"] is False and "no car has a lidar" in reply["error"]


GARBAGE = [None, True, 0, -1.5, math.nan, math.inf, "", "x", [], [1, 2], {}, {"a": 1}, ["box"]]
VALID = [
    ("ping", {}), ("truth", {}), ("reset", {}), ("clear_faults", {}),
    ("add_obstacle", {"obstacle": FREE_BOX}),
    ("remove_obstacle", {"obstacle_id": "crate_1"}),
    ("place_block", {"block": FREE_BLOCK}),
    ("remove_block", {"block_id": "red_block_1"}),
    ("set_pose", {"car": LIDAR, "x": 2.0, "y": 0.5, "yaw": 0.0}),
    ("fault", {"name": "link_drop", "car": LIDAR, "duration_s": 1.0, "outbound": False}),
    ("fault", {"name": "scan_stale", "car": LIDAR, "duration_s": 1.0}),
    ("fault", {"name": "manual_publisher", "car": LIDAR, "twist": {"linear_x": 0.3, "angular_z": 0.0}}),
]


def garbage_requests():
    """Each valid request with one argument (or one key of a nested mapping) replaced by garbage."""
    for op, base in VALID:
        for key in list(base) + ["bogus"]:
            for value in GARBAGE:
                yield op, {**base, key: value}
        for key, nested in base.items():
            if isinstance(nested, dict):
                for inner in nested:
                    for value in GARBAGE:
                        yield op, {**base, key: {**nested, inner: value}}


def test_valid_bases_are_accepted():
    for op, arguments in VALID:
        assert ask(FakeEmulator(), op, **arguments)["ok"] is True, (op, arguments)


def test_garbage_arguments_never_raise():
    """Values of the wrong type or shape in every argument: always a JSON-able reply, never an exception."""
    count = 0
    for op, arguments in garbage_requests():
        reply = handle_request(FakeEmulator(), {"id": "g", "op": op, **arguments})
        assert reply["id"] == "g" and isinstance(reply["ok"], bool), (op, arguments, reply)
        json.dumps(reply)
        count += 1
    assert count > 400


# ---------------------------------------------------------------- the topics

def test_topic_names_qos_and_rate_are_contract_4():
    assert (REQUEST_TOPIC, REPLY_TOPIC, TRUTH_TOPIC) == ("/emu/request", "/emu/reply", "/emu/truth")
    assert QOS_DEPTH == 50
    assert TRUTH_HZ == 20.0
    assert set(OPS) == {"ping", "truth", "reset", "add_obstacle", "remove_obstacle", "place_block", "remove_block",
                        "set_pose", "fault", "clear_faults"}
    assert set(FAULT_ARGUMENTS) == set(FAULT_NAMES)


def test_deeply_nested_json_is_refused_not_raised():
    reply = handle_message(FakeEmulator(), "[" * 100000 + "]" * 100000, ReplyCache())
    assert reply["ok"] is False and "not valid JSON" in reply["error"]


# ---------------------------------------------------------------- every op

def test_ping():
    emulator = FakeEmulator()
    reply = ask(emulator, "ping")
    assert reply["id"] == "req-1"
    assert result_of(reply) == {"cars": [CAMERA, LIDAR, GRIPPER], "t": 0.0, "pid": os.getpid()}


def test_truth_op_and_truth_object():
    emulator = FakeEmulator()
    emulator.world.step(0.5)
    before = time.time()
    result = result_of(ask(emulator, "truth"))
    world_truth = emulator.world.truth()
    assert set(result) == set(world_truth) | {"wall_time", "faults", "bridges", "lidar_motors"}
    assert {k: result[k] for k in world_truth} == world_truth
    assert before <= result["wall_time"] <= time.time()
    assert result["faults"] == []
    assert result["bridges"] == {car: {"alive": True, "commands": 0} for car in (CAMERA, LIDAR, GRIPPER)}
    assert result["lidar_motors"] == {LIDAR: True}
    json.dumps(result, allow_nan=False)
    assert truth(emulator)["t"] == 0.5


def test_add_and_remove_obstacle():
    emulator = FakeEmulator()
    assert result_of(ask(emulator, "add_obstacle", obstacle=FREE_BOX)) == {}
    assert "box_9" in emulator.world.truth()["obstacles"]
    assert result_of(ask(emulator, "remove_obstacle", obstacle_id="box_9")) == {}
    assert "box_9" not in emulator.world.truth()["obstacles"]


def test_place_and_remove_block():
    emulator = FakeEmulator()
    assert result_of(ask(emulator, "place_block", block=FREE_BLOCK)) == {}
    assert emulator.world.truth()["blocks"]["blue_block_9"]["x"] == 3.0
    assert result_of(ask(emulator, "remove_block", block_id="blue_block_9")) == {}
    assert "blue_block_9" not in emulator.world.truth()["blocks"]


def test_set_pose():
    emulator = FakeEmulator()
    assert result_of(ask(emulator, "set_pose", car=LIDAR, x=2.0, y=0.5, yaw=1.0)) == {}
    car = emulator.world.truth()["cars"][LIDAR]
    assert (car["x"], car["y"], car["yaw"]) == (2.0, 0.5, 1.0)


def test_scan_stale_without_car_covers_every_car_with_a_lidar():
    emulator = FakeEmulator()
    emulator.world.step(1.0)
    assert result_of(ask(emulator, "fault", name="scan_stale", duration_s=2.0)) == {"until": 3.0, "cars": [LIDAR]}
    assert emulator.faults.active("scan_stale", LIDAR, 2.9) is not None
    assert emulator.faults.active("scan_stale", LIDAR, 3.0) is None
    assert emulator.calls == [("fault_started", "scan_stale", LIDAR)]


def test_camera_blackout_with_and_without_car():
    emulator = FakeEmulator()
    assert result_of(ask(emulator, "fault", name="camera_blackout", duration_s=1.5, car=CAMERA))["until"] == 1.5
    assert result_of(ask(emulator, "fault", name="camera_blackout", duration_s=1.0))["cars"] == [CAMERA]
    assert emulator.faults.snapshot(0.0) == [{"name": "camera_blackout", "car": CAMERA, "until": 1.0}]


def test_gripper_stuck_defaults_to_every_car_with_a_gripper():
    emulator = FakeEmulator()
    assert result_of(ask(emulator, "fault", name="gripper_stuck", duration_s=2.0))["cars"] == [GRIPPER]
    assert emulator.faults.snapshot(0.0) == [{"name": "gripper_stuck", "car": GRIPPER, "until": 2.0}]


def test_link_drop_outbound_defaults_to_false():
    emulator = FakeEmulator()
    assert result_of(ask(emulator, "fault", name="link_drop", car=GRIPPER, duration_s=2.0))["until"] == 2.0
    assert result_of(ask(emulator, "fault", name="link_drop", car=LIDAR, duration_s=1.0, outbound=True))
    assert emulator.faults.snapshot(0.0) == [
        {"name": "link_drop", "car": GRIPPER, "until": 2.0, "outbound": False},
        {"name": "link_drop", "car": LIDAR, "until": 1.0, "outbound": True},
    ]


def test_manual_publisher_until_cleared_and_restarted():
    emulator = FakeEmulator()
    twist = {"linear_x": 0.3, "angular_z": -0.5}
    assert result_of(ask(emulator, "fault", name="manual_publisher", car=CAMERA, twist=twist)) == {
        "until": None, "cars": [CAMERA]}
    assert emulator.faults.active("manual_publisher", CAMERA, 1e6).detail("twist") == twist
    assert result_of(ask(emulator, "fault", name="manual_publisher", car=CAMERA, duration_s=4.0))["until"] == 4.0
    assert emulator.faults.active("manual_publisher", CAMERA, 0.0).detail("twist") is None
    assert emulator.calls == [
        ("fault_started", "manual_publisher", CAMERA),
        ("faults_ended", (("manual_publisher", CAMERA),)),  # the old node goes before the new one comes
        ("fault_started", "manual_publisher", CAMERA),
    ]


def test_clear_faults_ends_every_fault():
    emulator = FakeEmulator()
    ask(emulator, "fault", name="scan_stale", duration_s=5.0)
    ask(emulator, "fault", name="manual_publisher", car=GRIPPER)
    emulator.calls.clear()
    assert result_of(ask(emulator, "clear_faults")) == {"cleared": 2}
    assert emulator.faults.snapshot(0.0) == []
    assert emulator.calls == [("faults_ended", (("manual_publisher", GRIPPER), ("scan_stale", LIDAR)))]
    assert result_of(ask(emulator, "clear_faults")) == {"cleared": 0}
    assert len(emulator.calls) == 1  # nothing ended, nothing to tear down


def test_reset_restores_world_and_clears_faults_and_cars():
    emulator = FakeEmulator()
    fresh = World(sample_config()).truth()
    ask(emulator, "set_pose", car=LIDAR, x=2.0, y=0.5, yaw=1.0)
    ask(emulator, "place_block", block=FREE_BLOCK)
    ask(emulator, "remove_obstacle", obstacle_id="crate_1")
    emulator.world.apply_serial(GRIPPER, "153,1,153,1\n")
    emulator.world.step(1.0)
    ask(emulator, "fault", name="link_drop", car=LIDAR, duration_s=9.0)
    emulator.calls.clear()
    assert result_of(ask(emulator, "reset")) == {"t": 0.0}
    assert emulator.world.truth() == fresh
    assert emulator.faults.snapshot(0.0) == []
    assert emulator.calls == [("faults_ended", (("link_drop", LIDAR),)), ("reset_cars",)]


# ---------------------------------------------------------------- handle_message and the reply cache

def test_message_that_is_not_json_is_refused():
    reply = handle_message(FakeEmulator(), "{ping", ReplyCache())
    print("REJECTED:", reply["error"])
    assert reply["id"] is None and reply["ok"] is False and "not valid JSON" in reply["error"]


def test_message_that_is_not_an_object_is_refused():
    reply = handle_message(FakeEmulator(), "[1, 2]", ReplyCache())
    assert reply["ok"] is False and "must be a JSON object" in reply["error"]


def test_repeated_request_id_gets_the_first_reply_without_running_again():
    emulator, cache = FakeEmulator(), ReplyCache()
    text = json.dumps({"id": "same", "op": "place_block", "block": FREE_BLOCK})
    first = handle_message(emulator, text, cache)
    assert first["ok"] is True
    assert handle_message(emulator, text, cache) == first  # not "already used": it did not run twice
    other = handle_message(emulator, json.dumps({"id": "other", "op": "place_block", "block": FREE_BLOCK}), cache)
    assert other["ok"] is False and "already used" in other["error"]


def test_reply_cache_forgets_the_oldest_beyond_its_capacity():
    cache = ReplyCache(capacity=2)
    for key in ("a", "b", "c"):
        cache.put(key, {"id": key})
    assert cache.get("a") is None
    assert cache.get("b") == {"id": "b"} and cache.get("c") == {"id": "c"}
    with pytest.raises(ValueError, match="capacity must be a positive integer"):
        ReplyCache(capacity=0)
