"""B2: the camera driver's runtime steps (perception_node.drive_steps), paced and read back. Refusals first: a step
the driver does not answer (it dropped), refuses, or reads back different stops the sequence at that step; then a
good driver gets every step, settle_s apart (B2: steps sent back to back dropped camera_01's RealSense)."""
import pytest

pytest.importorskip("rclpy", reason="ROS 2 Python packages are not on the path")

from hive_car_stack.perception_node import drive_steps  # noqa: E402

STEPS = [["rgb_camera.color_profile", "424x240x15"], ["enable_color", False], ["enable_color", True],
         ["align_depth.enable", True]]


class Driver:
    """A fake camera driver: drops (stops answering) after `drop_after` sets, refuses `refuse`, ignores `ignore`."""

    def __init__(self, drop_after=None, refuse=(), ignore=()):
        self.values, self.sets, self.calls = {}, 0, []
        self.drop_after, self.refuse, self.ignore = drop_after, set(refuse), set(ignore)

    def dropped(self):
        return self.drop_after is not None and self.sets > self.drop_after

    def set_param(self, name, value):
        self.calls.append(("set", name, value))
        self.sets += 1
        if self.dropped():
            return False, False, None
        if name in self.refuse:
            return True, False, f"parameter '{name}' cannot be set because it was not declared"
        if name not in self.ignore:
            self.values[name] = value
        return True, True, ""

    def get_param(self, name):
        self.calls.append(("get", name))
        return (False, None) if self.dropped() else (True, self.values.get(name))


def run(driver, settle_s=8.0):
    lines, sleeps = [], []
    ok = drive_steps(STEPS, settle_s, driver.set_param, driver.get_param, sleeps.append, lines.append,
                     "/camera/camera")
    return ok, lines, sleeps


def test_a_driver_that_drops_mid_sequence_stops_it_at_that_step():
    driver = Driver(drop_after=2)                      # answers 2 sets, then nothing (the RealSense dropped)
    ok, lines, sleeps = run(driver)
    assert not ok and "no answer" in lines[-1] and "enable_color True" in lines[-1]
    assert [c for c in driver.calls if c[0] == "set"][-1] == ("set", "enable_color", True)
    assert sleeps == [8.0, 8.0]                         # nothing sent after the drop


def test_a_refused_step_stops_the_sequence():
    ok, lines, _ = run(Driver(refuse={"rgb_camera.color_profile"}))
    assert not ok and "successful=False" in lines[-1] and "not declared" in lines[-1]


def test_a_step_the_driver_does_not_take_is_caught_by_the_read_back():
    ok, lines, _ = run(Driver(ignore={"align_depth.enable"}))
    assert not ok and "read back align_depth.enable = None, not True" in lines[-1]


def test_a_good_driver_gets_every_step_read_back_and_paced():
    driver = Driver()
    ok, lines, sleeps = run(driver)
    assert ok and driver.values == {"rgb_camera.color_profile": "424x240x15", "enable_color": True,
                                    "align_depth.enable": True}
    assert [c[0] for c in driver.calls] == ["set", "get"] * len(STEPS)   # each step read back before the next
    assert sleeps == [8.0] * (len(STEPS) - 1)                             # settle_s between steps, none after
    assert sum("successful=True" in line for line in lines) == len(STEPS)


def test_a_driver_call_waits_for_an_answer_over_the_cars_wifi():
    """B4 desktop gate, 2026-12-05: over the lab Wi-Fi the camera car's RealSense driver answered get_parameters after
    38.8 s the first time (its node took 35 s to be discovered from the desktop), then after 5 to 33 s; with the fleet's
    DDS settings the slowest first answer seen was 70 s. Perception waited 20 s, refused its first step and did not
    start. Each driver call now waits DRIVER_CALL_S, above the slowest answer seen."""
    from hive_car_stack.perception_node import DRIVER_CALL_S
    assert DRIVER_CALL_S >= 70.0
