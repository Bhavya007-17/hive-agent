"""Tests for hive_car_emulator/faults.py: the fault registry (pure Python, simulated time from the caller).

Refusals first: every bad start is shown REJECTED before the registry is trusted with good ones.
"""
import json
import math
import threading

import pytest

from hive_car_emulator.faults import FAULT_NAMES, Fault, FaultRegistry

CAR = "car_a"
OTHER = "car_b"


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    "kwargs, expect",
    [
        pytest.param({"name": "scan_stall"}, "unknown fault 'scan_stall'", id="unknown_name"),
        pytest.param({"name": None}, "unknown fault None", id="name_none"),
        pytest.param({"car": ""}, "car must be a non-empty string", id="car_empty"),
        pytest.param({"car": 7}, "car must be a non-empty string", id="car_not_str"),
        pytest.param({"now": math.nan}, "now must be a finite number", id="now_nan"),
        pytest.param({"now": True}, "now must be a finite number", id="now_bool"),
        pytest.param({"now": "1.0"}, "now must be a finite number", id="now_str"),
        pytest.param({"duration_s": 0.0}, "duration_s must be a finite number > 0", id="duration_zero"),
        pytest.param({"duration_s": -1.0}, "duration_s must be a finite number > 0", id="duration_negative"),
        pytest.param({"duration_s": math.inf}, "duration_s must be a finite number > 0", id="duration_inf"),
        pytest.param({"duration_s": math.nan}, "duration_s must be a finite number > 0", id="duration_nan"),
        pytest.param({"duration_s": True}, "duration_s must be a finite number > 0", id="duration_bool"),
        pytest.param({"duration_s": "2"}, "duration_s must be a finite number > 0", id="duration_str"),
    ],
)
def test_start_refuses_bad_arguments(kwargs, expect):
    registry = FaultRegistry()
    arguments = {"name": "scan_stale", "car": CAR, "now": 1.0, "duration_s": 2.0, **kwargs}
    with pytest.raises(ValueError) as excinfo:
        registry.start(arguments.pop("name"), arguments.pop("car"), arguments.pop("now"), **arguments)
    print("REJECTED:", excinfo.value)
    assert expect in str(excinfo.value)
    assert registry.snapshot(1.0) == []  # nothing was registered


@pytest.mark.parametrize("now", [math.nan, None, "3"])
def test_reads_refuse_a_bad_now(now):
    registry = FaultRegistry()
    for read in (lambda: registry.active("scan_stale", CAR, now), lambda: registry.snapshot(now),
                 lambda: registry.expire(now)):
        with pytest.raises(ValueError, match="now must be a finite number"):
            read()


# ---------------------------------------------------------------- behaviour


def test_names_are_the_faults_of_contract_4_and_gripper_stuck():
    assert FAULT_NAMES == ("scan_stale", "camera_blackout", "link_drop", "manual_publisher", "gripper_stuck")


def test_timed_fault_covers_its_car_until_it_ends():
    registry = FaultRegistry()
    fault = registry.start("link_drop", CAR, 10.0, duration_s=2.5, outbound=False)
    assert fault == Fault("link_drop", CAR, 12.5, (("outbound", False),))
    assert registry.active("link_drop", CAR, 10.0) == fault
    assert registry.active("link_drop", CAR, 12.49) == fault
    assert registry.active("link_drop", CAR, 12.5) is None  # ends at until
    assert registry.active("link_drop", OTHER, 11.0) is None
    assert registry.active("scan_stale", CAR, 11.0) is None


def test_fault_without_duration_lasts_until_cleared():
    registry = FaultRegistry()
    fault = registry.start("manual_publisher", CAR, 3.0, twist=None)
    assert fault.until is None
    assert registry.active("manual_publisher", CAR, 1e9) == fault
    assert registry.expire(1e9) == ()
    assert registry.clear() == (fault,)
    assert registry.active("manual_publisher", CAR, 1e9) is None


def test_starting_the_same_fault_again_replaces_it():
    registry = FaultRegistry()
    registry.start("scan_stale", CAR, 0.0, duration_s=1.0)
    second = registry.start("scan_stale", CAR, 0.5, duration_s=5.0)
    assert registry.active("scan_stale", CAR, 2.0) == second
    assert len(registry.snapshot(2.0)) == 1


def test_faults_are_independent_per_car_and_name():
    registry = FaultRegistry()
    registry.start("scan_stale", CAR, 0.0, duration_s=1.0)
    registry.start("scan_stale", OTHER, 0.0, duration_s=3.0)
    registry.start("camera_blackout", CAR, 0.0, duration_s=3.0)
    assert registry.active("scan_stale", CAR, 2.0) is None
    assert registry.active("scan_stale", OTHER, 2.0) is not None
    assert registry.active("camera_blackout", CAR, 2.0) is not None


def test_snapshot_lists_active_faults_sorted_with_details():
    registry = FaultRegistry()
    registry.start("manual_publisher", OTHER, 1.0, twist={"linear_x": 0.3, "angular_z": 0.0})
    registry.start("link_drop", CAR, 1.0, duration_s=4.0, outbound=True)
    registry.start("camera_blackout", CAR, 1.0, duration_s=0.5)
    snapshot = registry.snapshot(2.0)
    assert snapshot == [
        {"name": "link_drop", "car": CAR, "until": 5.0, "outbound": True},
        {"name": "manual_publisher", "car": OTHER, "until": None, "twist": {"linear_x": 0.3, "angular_z": 0.0}},
    ]
    json.dumps(snapshot, allow_nan=False)
    snapshot[1]["twist"]["linear_x"] = 9.0  # a copy: the registry keeps its own value
    assert registry.snapshot(2.0)[1]["twist"]["linear_x"] == 0.3


def test_expire_removes_and_returns_only_the_ended_faults():
    registry = FaultRegistry()
    short = registry.start("scan_stale", CAR, 0.0, duration_s=1.0)
    long = registry.start("scan_stale", OTHER, 0.0, duration_s=3.0)
    endless = registry.start("manual_publisher", CAR, 0.0)
    assert registry.expire(0.5) == ()
    assert registry.expire(1.0) == (short,)
    assert registry.expire(1.0) == ()  # gone once returned
    assert registry.expire(10.0) == (long,)
    assert registry.snapshot(10.0) == [endless.as_dict()]


def test_clear_filters_by_name_and_car_and_returns_what_it_removed():
    registry = FaultRegistry()
    a = registry.start("link_drop", CAR, 0.0, duration_s=9.0, outbound=False)
    b = registry.start("link_drop", OTHER, 0.0, duration_s=9.0, outbound=False)
    c = registry.start("manual_publisher", CAR, 0.0)
    assert registry.clear("link_drop", CAR) == (a,)
    assert registry.clear(car=CAR) == (c,)
    assert registry.clear("scan_stale") == ()
    assert registry.clear() == (b,)
    assert registry.snapshot(0.0) == []


def test_detail_returns_a_copy_and_refuses_an_absent_key():
    fault = FaultRegistry().start("manual_publisher", CAR, 0.0, twist={"linear_x": 0.1, "angular_z": 0.2})
    twist = fault.detail("twist")
    twist["linear_x"] = 5.0
    assert fault.detail("twist") == {"linear_x": 0.1, "angular_z": 0.2}
    with pytest.raises(KeyError, match="has no detail 'outbound'"):
        fault.detail("outbound")


def test_fault_is_immutable():
    fault = Fault("scan_stale", CAR, 1.0)
    with pytest.raises(AttributeError):
        fault.until = 5.0


def test_concurrent_use_smoke():
    registry = FaultRegistry()
    errors = []

    def hammer(car):
        try:
            for i in range(300):
                registry.start("scan_stale", car, float(i), duration_s=0.5)
                registry.active("scan_stale", car, float(i))
                registry.snapshot(float(i))
                registry.expire(float(i) + 0.25)
        except Exception as exc:  # collected so the main thread can fail the test
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(f"car_{n}",)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert errors == []
    assert len(registry.snapshot(299.0)) == 6
