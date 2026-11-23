"""Tests for scripts/emu_ctl.py: command line -> control request, output and exit status (no ROS).

A fake client stands in for EmulatorControl; the real channel is exercised by
hive_car_emulator/test/test_emulator_ros.py and by the phase's self-check.
"""
import json
from pathlib import Path

import pytest

import emu_ctl
from hive_car_emulator.control_client import EmulatorControlError

REPO = Path(__file__).resolve().parents[2]
SAMPLE = {"t": 12.3456, "cars": {
    "lidar_01": {"x": 0.55, "y": 1.5, "yaw": -0.25, "v_left": 0.2613, "v_right": 0.2702, "blocked": False,
                 "wheel_cmd": {"left_pwm": 153, "left_dir": 1, "right_pwm": 153, "right_dir": 1}, "gripper": None},
    "gripper_01": {"x": 3.23, "y": 2.4, "yaw": 0.0, "v_left": 0.0, "v_right": 0.0, "blocked": True,
                   "wheel_cmd": {"left_pwm": 0, "left_dir": 1, "right_pwm": 0, "right_dir": 1}, "gripper": None}}}


class FakeControl:
    """Records what emu_ctl asks for; `outcome` is a result dict or an exception to raise."""

    calls = []

    def __init__(self, outcome=None):
        self.outcome = {} if outcome is None else outcome
        self.opened = []

    def __call__(self, domain_id, timeout_s):
        self.opened.append((domain_id, timeout_s))
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.closed = True

    def call(self, op, **arguments):
        self.calls = self.calls + [(op, arguments)]
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    on_resume = None  # called each time emu_ctl asks for the next sample

    def stream(self, duration_s, hz):
        self.calls = self.calls + [("stream", {"duration_s": duration_s, "hz": hz})]
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self._samples()

    def _samples(self):
        for sample in (SAMPLE, {**SAMPLE, "t": 12.45}):
            yield sample
            if self.on_resume is not None:
                self.on_resume()


def run(argv, outcome=None):
    control = FakeControl(outcome)
    control.calls = []
    status = emu_ctl.main(argv, connect=control)
    return status, control


OBSTACLE = {"id": "cone_1", "shape": "cylinder", "center": [2.0, 1.5], "radius_m": 0.05, "height_m": 0.3}
BLOCK = {"id": "b2", "label": "blue_block", "color": "blue", "center": [1.0, 1.0], "yaw": 0.0, "size_m": 0.05,
         "mass_kg": 0.1}

REQUESTS = [
    (["ping"], ("ping", {})),
    (["truth"], ("truth", {})),
    (["reset"], ("reset", {})),
    (["clear-faults"], ("clear_faults", {})),
    (["add-obstacle", json.dumps(OBSTACLE)], ("add_obstacle", {"obstacle": OBSTACLE})),
    (["remove-obstacle", "cone_1"], ("remove_obstacle", {"obstacle_id": "cone_1"})),
    (["place-block", json.dumps(BLOCK)], ("place_block", {"block": BLOCK})),
    (["remove-block", "b2"], ("remove_block", {"block_id": "b2"})),
    (["set-pose", "lidar_01", "1.5", "0.75", "-1.57"], ("set_pose", {"car": "lidar_01", "x": 1.5, "y": 0.75,
                                                                     "yaw": -1.57})),
    (["fault", "scan_stale", "--duration", "2"], ("fault", {"name": "scan_stale", "duration_s": 2.0})),
    (["fault", "link_drop", "--car", "lidar_01", "--duration", "3", "--outbound"],
     ("fault", {"name": "link_drop", "car": "lidar_01", "duration_s": 3.0, "outbound": True})),
    (["fault", "link_drop", "--car", "lidar_01", "--duration", "3"],
     ("fault", {"name": "link_drop", "car": "lidar_01", "duration_s": 3.0})),
    (["fault", "manual_publisher", "--car", "camera_01", "--twist", "0.3", "0"],
     ("fault", {"name": "manual_publisher", "car": "camera_01", "twist": {"linear_x": 0.3, "angular_z": 0.0}})),
]


@pytest.mark.parametrize("argv, expected", REQUESTS)
def test_command_line_becomes_the_contract_4_request(argv, expected, capsys):
    status, control = run(["--domain", "89"] + argv, outcome={"t": 1.5})
    assert status == 0
    assert control.calls == [expected]
    assert control.opened == [(89, emu_ctl.DEFAULT_TIMEOUT_S)] and control.closed is True
    assert json.loads(capsys.readouterr().out) == {"t": 1.5}


def test_control_domain_comes_from_the_laptop_fleet_file():
    status, control = run(["--timeout", "2.5", "ping"])
    assert status == 0 and control.opened == [(99, 2.5)]
    assert emu_ctl.control_domain_id(REPO) == 99


def test_watch_prints_one_compact_emulated_line_per_sample(capsys):
    status, control = run(["--domain", "89", "watch", "--seconds", "1.5", "--hz", "5"])
    assert status == 0 and control.calls == [("stream", {"duration_s": 1.5, "hz": 5.0})]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ("emulated truth t=12.35 | lidar_01 x=0.5500 y=1.5000 yaw=-0.2500 vl=+0.261 vr=+0.270 "
                        "pwm=153/153 blocked=0 | gripper_01 x=3.2300 y=2.4000 yaw=+0.0000 vl=+0.000 vr=+0.000 "
                        "pwm=0/0 blocked=1")
    assert len(lines) == 2 and lines[1].startswith("emulated truth t=12.45 | ")


def test_watch_prints_each_sample_before_the_next_one_arrives(capsys):
    # Regression (2026-11-23, A6 e and f): every line came only after the whole duration, so scripts/a6_probe.py
    # watch, which stamps each line with the wall time it arrives, got no truth before it stopped the child
    seen = []
    control = FakeControl()
    control.calls = []
    control.on_resume = lambda: seen.append(capsys.readouterr().out)
    assert emu_ctl.main(["--domain", "89", "watch", "--seconds", "1.5"], connect=control) == 0
    assert seen[0].startswith("emulated truth t=12.35 | ") and seen[0].count("\n") == 1
    assert seen[1].startswith("emulated truth t=12.45 | ")


# ---------------------------------------------------------------- refusals


@pytest.mark.parametrize("outcome, expect", [
    (EmulatorControlError("set_pose refused: car 'lidar_01' at (9, 9, 0) overlaps the outside of the arena"),
     "set_pose refused"),
    (TimeoutError("no reply from the emulator control channel in domain 89: is the emulator running?"),
     "is the emulator running?"),
])
def test_refusal_or_silence_exits_1_with_the_reason(outcome, expect, capsys):
    status, _ = run(["--domain", "89", "set-pose", "lidar_01", "9", "9", "0"], outcome=outcome)
    captured = capsys.readouterr()
    print("REJECTED:", captured.err.strip())
    assert status == 1 and captured.out == ""
    assert expect in captured.err


def test_a_fleet_file_that_does_not_validate_exits_1(tmp_path, capsys):
    (tmp_path / "fleet.laptop.yaml").write_text("schema: hive.fleet.v1\nprofile: laptop\n", encoding="utf-8")
    status, control = run(["--root", str(tmp_path), "ping"])
    captured = capsys.readouterr()
    print("REJECTED:", captured.err.strip())
    assert status == 1 and control.calls == [] and "does not validate" in captured.err


def test_a_value_the_client_refuses_exits_2(capsys):
    status, _ = run(["--domain", "89", "watch", "--seconds", "1"], outcome=ValueError("hz must be > 0"))
    assert status == 2 and "hz must be > 0" in capsys.readouterr().err


@pytest.mark.parametrize("argv", [
    [],
    ["jump"],
    ["set-pose", "lidar_01", "1.0", "north", "0"],
    ["set-pose", "lidar_01", "1.0"],
    ["watch"],
    ["fault"],
    ["fault", "link_drop", "--twist", "0.3"],
    ["add-obstacle", "{not json"],
    ["place-block", "[1, 2]"],
    ["--domain", "ninety", "ping"],
])
def test_usage_errors_exit_2_before_connecting(argv):
    control = FakeControl()
    with pytest.raises(SystemExit) as excinfo:
        emu_ctl.main(argv, connect=control)
    assert excinfo.value.code == 2
    assert control.opened == []
