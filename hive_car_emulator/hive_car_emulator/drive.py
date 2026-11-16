"""The lid-bot drive chain, copied, plus an emulated motor model (pure Python, no ROS).

Copied from knowledge/cache/lid-bot-ws (commit 87ba556), same arithmetic in the same order:

- twist_to_serial: the cmd_vel -> serial line arithmetic of src/esp_bridge/esp_bridge/motor_commands.py:30-51.
  A NaN input raises ValueError and an infinite one OverflowError, from int() exactly as in the real node,
  where the exception kills the bridge node (the ROS layer emulates that).
- esp_apply: the ESP firmware's line handling, src/motor_logic/motor_logic.ino:42-57.

Emulated (ASSUMED parameters, labelled emulated in the robot files): the dead-band wheel speed model,
its first-order lag and the differential-drive pose integration.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Tuple

from hive_car_emulator.geometry import wrap_angle
from hive_car_emulator.scene import Pose2D

ESP_MESSAGE_BYTES = 31  # motor_logic.ino:3,44: char message[32]; readBytesUntil('\n', message, sizeof(message) - 1)
ESP_PWM_MAX = 255  # motor_logic.ino:6,21: constrain(pwm, 0, 255)

_C_SPACE = rb"[ \t\n\v\f\r]*"
_C_INT = rb"([+-]?[0-9]+)"
# sscanf(message, "%d,%d,%d,%d"): %d skips whitespace, a literal ',' does not; anything after the 4th int is ignored.
_ESP_LINE_RE = re.compile(_C_SPACE + _C_INT + (rb"," + _C_SPACE + _C_INT) * 3)


@dataclass(frozen=True)
class SerialCommand:
    """One serial line's worth of motor command: PWM and direction per side."""

    left_pwm: int
    left_dir: int
    right_pwm: int
    right_dir: int

    @property
    def line(self) -> str:
        """The line as the bridge writes it (motor_commands.py:51)."""
        return f"{self.left_pwm},{self.left_dir},{self.right_pwm},{self.right_dir}\n"


def twist_to_serial(
    linear_x: float, angular_z: float, wheel_base_m: float, pwm_full_scale_mps: float, pwm_max: int
) -> SerialCommand:
    """The serial command the bridge sends for one Twist (motor_commands.py:30-51)."""
    left_velocity = linear_x - (angular_z * wheel_base_m) / 2
    right_velocity = linear_x + (angular_z * wheel_base_m) / 2
    left_speed = abs(left_velocity)
    right_speed = abs(right_velocity)
    left_forward = 0 if left_velocity < 0 else 1
    right_forward = 0 if right_velocity < 0 else 1
    left_pwm = min(int(left_speed / pwm_full_scale_mps * pwm_max), pwm_max)
    right_pwm = min(int(right_speed / pwm_full_scale_mps * pwm_max), pwm_max)
    return SerialCommand(left_pwm, left_forward, right_pwm, right_forward)


def _constrain_pwm(value: int) -> int:
    return min(max(value, 0), ESP_PWM_MAX)


def esp_apply(line: str) -> Tuple[Optional[SerialCommand], str]:
    """What the ESP does with one serial line: (the command now driving the motors, reply) or (None, "ERR").

    One call is one message: the bytes up to the first '\\n', at most 31 of them, cut at a NUL (C string).
    Four integers with C sscanf("%d,%d,%d,%d") semantics -> PWM constrained to 0..255, direction 1 forward
    and any other value backward (returned as 0), reply "OK". Anything else -> (None, "ERR") and the motors
    keep their previous command. C %d overflow is undefined; newlib saturates, and after the constrain and
    the `dir == 1` test that gives the same result as Python's unbounded int.
    """
    if not isinstance(line, str):
        raise TypeError(f"esp_apply takes a str line, got {type(line).__name__}")
    message = line.encode("utf-8", "replace").split(b"\n", 1)[0][:ESP_MESSAGE_BYTES].split(b"\0", 1)[0]
    match = _ESP_LINE_RE.match(message)
    if match is None:
        return None, "ERR"
    left_pwm, left_dir, right_pwm, right_dir = (int(group) for group in match.groups())
    command = SerialCommand(
        _constrain_pwm(left_pwm), 1 if left_dir == 1 else 0, _constrain_pwm(right_pwm), 1 if right_dir == 1 else 0
    )
    return command, "OK"


@dataclass(frozen=True)
class MotorParams:
    """Emulated speed model of one wheel (the drive.* facts of contract 2, one side's gain)."""

    pwm_start: int
    pwm_dead: int
    pwm_max: int
    top_speed_mps: float
    gain: float
    time_constant_s: float

    def __post_init__(self):
        if not (self.pwm_dead <= self.pwm_start <= self.pwm_max and self.pwm_dead < self.pwm_max):
            raise ValueError(
                f"need pwm_dead <= pwm_start <= pwm_max and pwm_dead < pwm_max, got pwm_dead={self.pwm_dead} "
                f"pwm_start={self.pwm_start} pwm_max={self.pwm_max}"
            )
        if not (self.top_speed_mps > 0 and self.gain > 0):
            raise ValueError(f"need top_speed_mps > 0 and gain > 0, got {self.top_speed_mps} and {self.gain}")
        if not self.time_constant_s >= 0:
            raise ValueError(f"need time_constant_s >= 0, got {self.time_constant_s}")


def wheel_target_speed(pwm: int, direction: int, params: MotorParams) -> float:
    """Steady wheel speed (m/s, signed) for a held PWM and direction; 0.0 inside the dead band."""
    if pwm == 0 or pwm < params.pwm_start:
        return 0.0
    sign = 1.0 if direction == 1 else -1.0
    return sign * params.gain * params.top_speed_mps * (pwm - params.pwm_dead) / (params.pwm_max - params.pwm_dead)


def _check_lag(dt: float, time_constant_s: float) -> None:
    if not (dt >= 0 and time_constant_s >= 0):
        raise ValueError(f"lag needs dt >= 0 and time_constant_s >= 0, got {dt!r} and {time_constant_s!r}")


def lag(current: float, target: float, dt: float, time_constant_s: float) -> float:
    """Wheel speed after dt of first-order response toward a constant target (exact); tau 0 jumps to target."""
    _check_lag(dt, time_constant_s)
    if time_constant_s == 0:
        return target
    return target + (current - target) * math.exp(-dt / time_constant_s)


def lag_mean(current: float, target: float, dt: float, time_constant_s: float) -> float:
    """Mean wheel speed over dt while it follows lag(): the exact integral divided by dt.

    world.py integrates the pose with these means, so each wheel's distance in a step is exact.
    """
    _check_lag(dt, time_constant_s)
    if time_constant_s == 0:
        return target
    if dt == 0:
        return current
    x = dt / time_constant_s
    return target + (current - target) * (-math.expm1(-x) / x)


def integrate(pose: Pose2D, v_left: float, v_right: float, track_m: float, dt: float) -> Pose2D:
    """Exact differential-drive motion over dt with constant wheel speeds; yaw wrapped to (-pi, pi].

    omega = (v_right - v_left) / track_m. The chord form (length v*dt*sin(h)/h along yaw + h, h = omega*dt/2)
    equals the circular arc and has no cancellation for small omega; omega == 0 is the straight line.
    """
    if not track_m > 0:
        raise ValueError(f"track_m must be > 0, got {track_m!r}")
    v = (v_left + v_right) / 2
    turn = (v_right - v_left) / track_m * dt
    half = turn / 2
    chord = v * dt * (math.sin(half) / half if half != 0 else 1.0)
    heading = pose.yaw + half
    return Pose2D(pose.x + chord * math.cos(heading), pose.y + chord * math.sin(heading), wrap_angle(pose.yaw + turn))
