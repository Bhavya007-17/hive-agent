"""Calibration steps -> self-measured values (B3, pure). Every input is what visual odometry or the depth measured.

One dynamic step is one timed move through the cmd guard (exact duration T, from rest, then rest again). The
scalar `s` of a step is the robot's motion along its axis from the pose right before the step: metres along the
floor track of the optical axis for a v step, radians counter-clockwise about the floor's up for a w step.

    still_noise(values)                    the largest deviation from the median while standing still
    moved(d, noise, factor)                VO moved beyond its noise: |d| > factor * noise
    ramp_floor(steps, noise, factor)       the first command that moved, confirmed by the next step
    levels(floor, cap, lo_frac, hi_frac)   the two gain levels between the floor and the cap (commands)
    next_level / pick_levels               B3: gain levels by measured speed, never past the policy cap
    gain(d, cmd, T)                        achieved / commanded, rest to rest: |d| / (|cmd| T)
    fit_lag(t, s, t_cmd, T, d_rest, ...)   first-order motor lag tau of one step (the pulse response)
    coast(rest, received, t_stop)          what the robot still moved after the stop, seen from the newest reading
    floor_plane(states)                    camera height, pitch and roll from perception's floor fits

For a first-order lag the rest-to-rest displacement of a pulse is exactly gain * cmd * T, whatever the lag and
any pure delay: the gain needs no clock alignment. The lag needs the shape of the response: s(t) of the pulse
response x(t) = v [ramp(t - t0) - ramp(t - t0 - T)], ramp(u) = u - tau (1 - exp(-u / tau)) (u >= 0), v = d_rest / T,
fitted over the step start t0 and tau (a pure delay goes into t0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import frames


class CalibrationError(ValueError):
    """A measurement that cannot give a value (too few samples, no motion, VO not updating); says what happened."""


def still_noise(values) -> float:
    """The largest |value - median| of readings taken standing still. Refused below 3 readings or at exactly 0
    (odometry that does not change at all is not updating)."""
    v = np.asarray(list(values), dtype=float)
    if v.size < 3:
        raise CalibrationError(f"standing-still noise needs at least 3 VO readings, got {v.size}")
    noise = float(np.max(np.abs(v - np.median(v))))
    if not noise > 0:
        raise CalibrationError("VO did not change at all over the standing-still window: odometry is not updating")
    return noise


def settled(values, threshold: float) -> bool:
    """True when readings over a rest window show no drift: the medians of its first and second half differ by at
    most threshold. A median ignores a single VO spike (the real camera car's VO jitters +-1 cm and spikes after a
    move, so a max - min spread never settled); a robot still moving shows as the halves' difference. Needs 2+
    readings (two: their difference; the emulated camera's 5 Hz puts two in a 0.4 s window)."""
    v = list(values)
    if len(v) < 2:
        return False
    half = len(v) // 2
    return abs(float(np.median(v[:half])) - float(np.median(v[len(v) - half:]))) <= threshold


def moved(displacement: float, noise: float, factor: float) -> bool:
    """True when |displacement| is beyond factor x the standing-still noise."""
    return abs(displacement) > factor * noise


@dataclass(frozen=True)
class RampResult:
    command: float          # the first command that moved (confirmed by the next)
    sign: int               # +1 / -1: the direction VO saw it move (forward / counter-clockwise positive)
    index: int


def ramp_floor(steps, noise: float, factor: float) -> RampResult | None:
    """steps: [(command, displacement)] in ramp order. The first step that moved beyond the noise and whose next
    step moved too (the A1 rule: the first yes, confirmed by the next); None when no such pair. Both moves of the
    pair must agree in direction, else the floor is refused (a wobble, not a drive)."""
    for i in range(len(steps) - 1):
        (cmd, d), (_, d_next) = steps[i], steps[i + 1]
        if moved(d, noise, factor) and moved(d_next, noise, factor):
            if (d > 0) != (d_next > 0):
                raise CalibrationError(f"steps {i} and {i + 1} moved in opposite directions ({d:+.4g}, {d_next:+.4g})")
            return RampResult(float(cmd), 1 if d > 0 else -1, i)
    return None


def levels(floor: float, cap: float, lo_frac: float, hi_frac: float) -> tuple[float, float]:
    """(lo, hi) command levels: lo_frac and hi_frac of the way from the floor to the cap (policy fractions)."""
    if not 0 < floor < cap:
        raise CalibrationError(f"the floor {floor:g} must lie between 0 and the cap {cap:g}")
    if not 0 < lo_frac < hi_frac <= 1:
        raise CalibrationError(f"need 0 < lo_frac < hi_frac <= 1, got {lo_frac:g}, {hi_frac:g}")
    span = cap - floor
    return round(floor + span * lo_frac, 4), round(floor + span * hi_frac, 4)


def next_level(levels, cap: float, target: float, factor: float):
    """The next gain level's command, None when done. levels: [{cmd, achieved}] measured so far (rising). Done once
    the last one reached the target speed or the command cap; else the command `factor` x the last, never beyond the
    one the response measured so far predicts at the target (the local slope through the last two levels, or through
    zero with one) nor beyond the cap, and None when that is under 5 % above the last command."""
    last = levels[-1]
    if last["achieved"] >= target or last["cmd"] >= cap - 1e-9:
        return None
    if len(levels) >= 2 and last["cmd"] > levels[-2]["cmd"] and last["achieved"] > levels[-2]["achieved"]:
        slope = (last["achieved"] - levels[-2]["achieved"]) / (last["cmd"] - levels[-2]["cmd"])
    else:
        slope = last["achieved"] / last["cmd"]
    if not slope > 0:
        return None
    nxt = min(last["cmd"] * factor, last["cmd"] + (target - last["achieved"]) / slope, cap)
    return round(nxt, 4) if nxt > last["cmd"] * 1.05 else None


def pick_levels(levels, cap: float, lo_frac: float):
    """(lo, hi) of the measured levels: hi the last, lo the one (other than hi) nearest lo_frac of the way from the
    floor level's speed to the cap."""
    floor = levels[0]["achieved"]
    target = floor + (cap - floor) * lo_frac
    lo = min(levels[:-1], key=lambda l: abs(l["achieved"] - target))
    return lo, levels[-1]


def gain(displacement: float, command: float, duration_s: float) -> float:
    """Achieved / commanded over one timed step, rest to rest: |d| / (|cmd| T)."""
    if command == 0 or not duration_s > 0:
        raise CalibrationError("a gain needs a nonzero command and a positive duration")
    return abs(displacement) / (abs(command) * duration_s)


def _ramp(u, tau):
    u = np.maximum(u, 0.0)
    if tau <= 0:
        return u
    return u - tau * (1.0 - np.exp(-u / tau))


def pulse(t, t0: float, duration_s: float, v: float, tau: float):
    """The first-order pulse response x(t) of a step of speed v from t0 to t0 + T (module doc)."""
    t = np.asarray(t, dtype=float)
    return v * (_ramp(t - t0, tau) - _ramp(t - t0 - duration_s, tau))


@dataclass(frozen=True)
class LagFit:
    tau_s: float
    t0: float               # the fitted step start on the readings' clock
    rms: float              # residual (units of s)
    samples: int


def fit_lag(t, s, t_cmd: float, duration_s: float, d_rest: float, *, tau_max_s: float, t0_window_s: float,
            tau_step_s: float = 0.0025, t0_step_s: float = 0.0025) -> LagFit:
    """The first-order lag of one step: least squares over tau in [0, tau_max_s] and the start t0 within
    t_cmd +- t0_window_s (t: reading stamps, s: the readings from the step's start pose, d_rest: its rest value).
    At least 4 readings must fall inside the motion (between t_cmd - window and the last reading)."""
    t, s = np.asarray(t, dtype=float), np.asarray(s, dtype=float)
    if t.size < 4:
        raise CalibrationError(f"the lag fit needs at least 4 VO readings around the step, got {t.size}")
    if d_rest == 0:
        raise CalibrationError("the step did not move: no lag to fit")
    v = d_rest / duration_s
    taus = np.arange(0.0, tau_max_s + tau_step_s / 2, tau_step_s)
    t0s = np.arange(t_cmd - t0_window_s, t_cmd + t0_window_s + t0_step_s / 2, t0_step_s)
    best = (math.inf, 0.0, 0.0)
    for tau in taus:
        # (t0s, samples): the model for every start at once
        x = v * (_ramp(t[None, :] - t0s[:, None], tau) - _ramp(t[None, :] - t0s[:, None] - duration_s, tau))
        sse = np.sum((x - s[None, :]) ** 2, axis=1)
        k = int(np.argmin(sse))
        if sse[k] < best[0]:
            best = (float(sse[k]), float(tau), float(t0s[k]))
    sse, tau, t0 = best
    return LagFit(round(tau, 4), t0, math.sqrt(sse / t.size), int(t.size))


def coast(rest_value: float, received, t_stop: float) -> float:
    """received: [(receive time, value)] of one step in the order they arrived. The robot's further motion after
    the stop at t_stop (local time), seen from the newest reading received by then: rest_value - that reading.
    This is what a controller that stops on its newest reading must allow for (lag, command and VO delays)."""
    before = [value for when, value in received if when <= t_stop]
    if not before:
        raise CalibrationError("no VO reading arrived before the stop")
    return rest_value - before[-1]


@dataclass(frozen=True)
class FloorPlane:
    height_m: float
    pitch_down_deg: float
    roll_deg: float
    normal: tuple
    spread_height_m: float  # max |height - median| over the fits
    spread_deg: float       # max angle between a fit's normal and the median normal
    fits: int


def floor_plane(states, min_fits: int) -> FloorPlane:
    """The median of perception's floor fits (hive.perception-state.v1 `floor`: ok, normal, camera_height_m), at
    least min_fits good ones. The normal points up in the optical frame (hive_agent.perception.depth.Floor)."""
    fits = [s for s in states if isinstance(s, dict) and s.get("ok") and s.get("normal") is not None]
    if len(fits) < min_fits:
        raise CalibrationError(f"the floor plane needs {min_fits} good floor fits, got {len(fits)} of {len(states)}")
    normals = np.array([frames.up_from_normal(f["normal"]) for f in fits])
    heights = np.array([float(f["camera_height_m"]) for f in fits])
    n = np.median(normals, axis=0)
    n = n / np.linalg.norm(n)
    h = float(np.median(heights))
    pitch, roll = frames.pitch_roll_deg(n)
    spread_deg = float(np.degrees(np.max(np.arccos(np.clip(normals @ n, -1.0, 1.0)))))
    return FloorPlane(round(h, 4), round(pitch, 3), round(roll, 3), tuple(round(float(c), 6) for c in n),
                      round(float(np.max(np.abs(heights - h))), 4), round(spread_deg, 3), len(fits))
