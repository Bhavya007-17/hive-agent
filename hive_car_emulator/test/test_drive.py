"""Tests for hive_car_emulator/drive.py: the lid-bot bridge and ESP firmware, copied, and the motor model.

Golden values are worked by hand from knowledge/cache/lid-bot-ws: motor_commands.py:30-51 (cmd_vel ->
serial line) and motor_logic.ino:42-57 (serial line -> motors).
"""
import math

import pytest

from hive_car_emulator.drive import (
    MotorParams,
    SerialCommand,
    esp_apply,
    integrate,
    lag,
    lag_mean,
    twist_to_serial,
    wheel_target_speed,
)
from hive_car_emulator.scene import Pose2D

WHEEL_BASE, FULL_SCALE, PWM_MAX = 0.2032, 0.5, 255


@pytest.mark.parametrize(
    "linear_x, angular_z, expected",
    [
        (0.3, 0.0, (153, 1, 153, 1)),
        (0.05, 0.0, (25, 1, 25, 1)),
        (0.5, 0.0, (255, 1, 255, 1)),
        (2.0, 0.0, (255, 1, 255, 1)),  # clamped to pwm_max
        (0.299, 0.0, (152, 1, 152, 1)),  # int() truncates 152.49
        (-0.3, 0.0, (153, 0, 153, 0)),
        (-2.0, 0.0, (255, 0, 255, 0)),
        (0.0, 1.0, (51, 0, 51, 1)),  # pure rotation: 0.1016 m/s per wheel, opposite directions
        (0.0, -1.0, (51, 1, 51, 0)),
        (0.2, 1.0, (50, 1, 153, 1)),
        (0.4, -1.0, (255, 1, 152, 1)),
        (0.0, 0.0, (0, 1, 0, 1)),
        (-0.0, 0.0, (0, 1, 0, 1)),  # -0.0 < 0 is false: direction 1
        (-0.001, 0.0, (0, 0, 0, 0)),  # a tiny reverse speed gives PWM 0 with direction 0
    ],
)
def test_twist_to_serial_golden(linear_x, angular_z, expected):
    command = twist_to_serial(linear_x, angular_z, WHEEL_BASE, FULL_SCALE, PWM_MAX)
    assert (command.left_pwm, command.left_dir, command.right_pwm, command.right_dir) == expected
    assert command.line == "{},{},{},{}\n".format(*expected)


@pytest.mark.parametrize(
    "linear_x, angular_z, error",
    [
        (math.nan, 0.0, ValueError),
        (0.0, math.nan, ValueError),
        (math.inf, 0.0, OverflowError),
        (-math.inf, 0.0, OverflowError),
        (0.0, math.inf, OverflowError),
        (math.inf, math.inf, ValueError),  # the left wheel is converted first: inf - inf = nan
    ],
)
def test_twist_to_serial_non_finite_raises_like_int(linear_x, angular_z, error):
    with pytest.raises(error):
        twist_to_serial(linear_x, angular_z, WHEEL_BASE, FULL_SCALE, PWM_MAX)


@pytest.mark.parametrize(
    "line, expected",
    [
        ("153,1,153,1\n", (153, 1, 153, 1)),
        ("0,1,0,1\n", (0, 1, 0, 1)),
        ("  \t153,1,153,1\n", (153, 1, 153, 1)),  # %d skips leading whitespace
        ("153, 1,\t153, 1\n", (153, 1, 153, 1)),  # ... before every integer
        ("153,1,153,1xyz\n", (153, 1, 153, 1)),  # trailing garbage after the 4th int is ignored
        ("153,1,153,1,9\r\n", (153, 1, 153, 1)),
        ("100,1,100,1", (100, 1, 100, 1)),  # no newline: the ESP applies it after its read timeout
        ("+100,1,-0,1\n", (100, 1, 0, 1)),
        ("300,1,-20,0\n", (255, 1, 0, 0)),  # constrain(pwm, 0, 255)
        ("100,7,100,-1\n", (100, 0, 100, 0)),  # direction: 1 forward, anything else backward
        ("99999999999999999999,1,1,1\n", (255, 1, 1, 1)),
        ("1,1,1,1\n2,1,2,1\n", (1, 1, 1, 1)),  # one call applies one line
        (" " * 20 + "100,1,100,1", (100, 1, 100, 1)),  # 31 bytes: fits the ESP's buffer
        ("153,1,153", None),
        ("153 ,1,153,1\n", None),  # a literal ',' does not skip whitespace
        ("a,1,1,1\n", None),
        ("1.5,1,1,1\n", None),
        ("0x10,1,1,1\n", None),
        ("- 5,1,1,1\n", None),
        ("1_0,1,1,1\n", None),  # Python int() would accept this, C %d does not
        ("١٢,1,1,1\n", None),  # non-ASCII digits
        ("\x00100,1,100,1\n", None),  # sscanf stops at the NUL
        (" " * 21 + "100,1,100,1", None),  # 32 bytes: the ESP reads 31 and misses the 4th int
        ("\n", None),
        ("", None),
    ],
)
def test_esp_apply_golden(line, expected):
    command, reply = esp_apply(line)
    if expected is None:
        assert (command, reply) == (None, "ERR")
    else:
        assert reply == "OK"
        assert command == SerialCommand(*expected)


MOTOR = MotorParams(pwm_start=60, pwm_dead=40, pwm_max=255, top_speed_mps=0.45, gain=0.98, time_constant_s=0.15)


@pytest.mark.parametrize(
    "pwm, direction, expected",
    [
        (0, 1, 0.0),
        (25, 1, 0.0),
        (59, 1, 0.0),  # below pwm_start: the wheel does not turn
        (60, 1, 0.98 * 0.45 * 20 / 215),
        (153, 1, 0.98 * 0.45 * 113 / 215),
        (255, 1, 0.98 * 0.45),
        (153, 0, -0.98 * 0.45 * 113 / 215),
        (153, 7, -0.98 * 0.45 * 113 / 215),
    ],
)
def test_wheel_target_speed(pwm, direction, expected):
    assert wheel_target_speed(pwm, direction, MOTOR) == pytest.approx(expected, rel=1e-12)


def test_motor_params_refuse_unusable_values():
    with pytest.raises(ValueError, match="pwm_dead"):
        MotorParams(pwm_start=60, pwm_dead=70, pwm_max=255, top_speed_mps=0.45, gain=1.0, time_constant_s=0.1)
    with pytest.raises(ValueError, match="time_constant_s"):
        MotorParams(pwm_start=60, pwm_dead=40, pwm_max=255, top_speed_mps=0.45, gain=1.0, time_constant_s=-0.1)


def test_lag_and_lag_mean():
    assert lag(1.0, 0.0, 0.15, 0.15) == pytest.approx(math.exp(-1.0))
    assert lag(0.3, 0.7, 0.1, 0.0) == 0.7  # no lag
    assert lag(lag(0.1, 0.5, 0.04, 0.15), 0.5, 0.06, 0.15) == pytest.approx(lag(0.1, 0.5, 0.1, 0.15))
    assert lag_mean(0.3, 0.7, 0.1, 0.0) == 0.7
    assert lag_mean(0.3, 0.7, 0.0, 0.15) == 0.3
    n = 100000  # midpoint rule over the lag curve
    numeric = sum(lag(0.1, 0.5, (i + 0.5) * 0.2 / n, 0.15) for i in range(n)) / n
    assert lag_mean(0.1, 0.5, 0.2, 0.15) == pytest.approx(numeric, abs=1e-9)
    for bad in ((0.0, 1.0, -0.1, 0.15), (0.0, 1.0, 0.1, -0.15)):
        with pytest.raises(ValueError):
            lag(*bad)
        with pytest.raises(ValueError):
            lag_mean(*bad)


def test_integrate_straight_rotation_and_arc():
    assert integrate(Pose2D(0.0, 0.0, 0.0), 0.2, 0.2, WHEEL_BASE, 1.0) == Pose2D(0.2, 0.0, 0.0)
    turned = integrate(Pose2D(1.0, 1.0, 0.0), -0.1016, 0.1016, WHEEL_BASE, math.pi / 2)  # omega = 1 rad/s
    assert (turned.x, turned.y, turned.yaw) == pytest.approx((1.0, 1.0, math.pi / 2))
    v_left, v_right = 1.0 - WHEEL_BASE / 2, 1.0 + WHEEL_BASE / 2  # radius 1 m, omega 1 rad/s
    arc = integrate(Pose2D(0.0, 0.0, 0.0), v_left, v_right, WHEEL_BASE, math.pi / 2)
    assert (arc.x, arc.y, arc.yaw) == pytest.approx((1.0, 1.0, math.pi / 2))
    halves = integrate(integrate(Pose2D(0.5, 0.2, 3.0), 0.1, 0.3, WHEEL_BASE, 0.7), 0.1, 0.3, WHEEL_BASE, 0.7)
    whole = integrate(Pose2D(0.5, 0.2, 3.0), 0.1, 0.3, WHEEL_BASE, 1.4)
    assert (halves.x, halves.y, halves.yaw) == pytest.approx((whole.x, whole.y, whole.yaw), abs=1e-12)
    assert -math.pi < whole.yaw <= math.pi  # 3.0 + 1.38 rad wrapped
    nearly = integrate(Pose2D(0.0, 0.0, 0.0), 0.2, 0.2 + 1e-12, WHEEL_BASE, 1.0)
    assert (nearly.x, nearly.y) == pytest.approx((0.2, 0.0), abs=1e-12)
    with pytest.raises(ValueError, match="track_m"):
        integrate(Pose2D(0.0, 0.0, 0.0), 0.2, 0.2, 0.0, 1.0)
