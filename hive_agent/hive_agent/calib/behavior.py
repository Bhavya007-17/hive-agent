"""The behaviour configuration of one body (B3): what turn / drive and the depth bumper read, from the body with its
self-measured overlay and arena/policy.yaml. The behaviour node builds it again at every start, so a new
calibration is used at once, and a due one refuses the start (calibration_due).

Every number is labelled by where it comes from: self_measured (robots/<id>.self.yaml: floors, gains, coast, the
camera's height / pitch / roll), declared / observed (wheel base, camera rate), the body's safety caps (= policy
speed_caps, tested) and policy (behavior.*, the bumper's margin behavior.margin_m, calibration.*).

Turns are pivots on one wheel (calibrate.py measures them so): the slowest turn a robot makes, and it creeps forward
(the depth bumper watches it). Behaviours cruise at the calibration's low level (its speed measured within the caps).

The bumper's basis: `corridor` when body.width_m is known (B2's corridor of that width), else `view` (every obstacle
point the depth sees ahead; the person's choice in B3 while the footprint is unknown). Its distances are from the
camera; the body's front sits front_offset_m = body.length_m / 2 - camera.mount_x_m ahead of it when both are known,
else the offset is unknown and the margin is kept from the camera (labelled `from_camera`).
"""
from __future__ import annotations

from pathlib import Path

from hive_agent.body import loader
from hive_agent.policy import load_policy, policy_path

from . import overlay

SCHEMA = "hive.behavior-config.v1"
BEHAVIOR_POLICY = ("state_hz", "control_hz", "turn_tol_deg", "drive_tol_m", "heading_gain_per_s",
                   "vo_stale_periods", "bumper_stale_periods", "max_corrections", "timeout_factor", "rest_m",
                   "rest_deg", "margin_m", "pulse_s")
CALIBRATION_POLICY = ("rest_s", "settle_max_s", "max_age_h")
APPROACH_POLICY = ("range_tol_m", "bearing_tol_deg", "turn_first_deg", "slow_m", "stall_pulses")   # B4: the approach behaviour


class BehaviorConfigError(ValueError):
    """A body that has no behaviours at all (no drive, camera or depth); the message says what is missing."""


def achieved(cmd: float, lo_cmd: float, lo_gain: float, hi_cmd: float, hi_gain: float) -> float:
    """The achieved speed at a command magnitude: the line through the two self-measured levels (lo_cmd,
    lo_cmd * lo_gain) and (hi_cmd, hi_cmd * hi_gain); magnitudes only."""
    a_lo, a_hi = lo_cmd * lo_gain, hi_cmd * hi_gain
    if hi_cmd == lo_cmd:
        return abs(cmd) * lo_gain
    return max(0.0, a_lo + (abs(cmd) - lo_cmd) * (a_hi - a_lo) / (hi_cmd - lo_cmd))


def level(floor: float, cap: float, frac: float) -> float:
    return round(floor + (cap - floor) * frac, 4)


def behavior_config(root, robot_id: str, profile: str, now=None) -> dict:
    """The behaviour configuration (module doc). Raises BehaviorConfigError for a body without the behaviour
    primitive's features; a due calibration is not an error: `calibrated` false and `due` say why."""
    root = Path(root)
    robots = root / "robots"
    body = loader.load_body(robots, robot_id, profile)
    missing = [f for f in ("drive", "camera", "depth") if f not in [i.id for i in list(body.model.sensors)
                                                                   + list(body.model.actuators)]]
    if missing:
        raise BehaviorConfigError(f"{robot_id} has no {', '.join(missing)}: no behaviours (they need drive + camera "
                                  "+ depth)")
    base = loader.load_body(robots, robot_id, profile, with_self=False)
    policy = load_policy(policy_path(root))
    doc = overlay.read_self(root, robot_id)
    due = overlay.calibration_due(doc, base.digest, profile, policy.value("calibration.max_age_h"), now)

    def value(key):
        fact = body.facts.get(key)
        return None if fact is None else fact.value

    caps = {"v_max_mps": float(body.safety["v_max_mps"]), "w_max_radps": float(body.safety["w_max_radps"])}
    width, length = value("body.width_m"), value("body.length_m")
    # the body's front ahead of the camera, for the emulator's footprint only: centred on the axle midpoint with an
    # emulated camera mount (length / 2 - mount_x). The real cars' URDFs put the axle near the rear (0.18-0.25 m
    # behind the front) and calibrate's camera.mount_x_m is the pivot geometry's effective offset, not the mount;
    # with no such mount in the body (base) the bumper keeps the camera as the front (from_camera; on the camera
    # car's URDF the D435 sits on the frontmost face)
    mount_x = base.facts["camera.mount_x_m"].value if "camera.mount_x_m" in base.facts else None
    front = None if length is None or mount_x is None else round(length / 2 - mount_x, 4)
    cfg = {
        "schema": SCHEMA, "robot_id": robot_id, "profile": profile, "body_digest": base.digest,
        "calibrated": due is None, "due": due,
        "caps": caps, "wheel_base_m": value("drive.wheel_base_m"),
        "camera": {"rate_hz": value("camera.rate_hz"), "frame_id": value("camera.frame_id")},
        "bumper": {"margin_m": policy.value("behavior.margin_m"), "basis": "corridor" if width else "view",
                   "width_m": width, "length_m": length, "front_offset_m": front,
                   "reference": "body_front" if front is not None else "from_camera"},
        "policy": {**{f"behavior.{k}": policy.value(f"behavior.{k}") for k in BEHAVIOR_POLICY},
                   **{f"calibration.{k}": policy.value(f"calibration.{k}") for k in CALIBRATION_POLICY},
                   **{f"approach.{k}": policy.value(f"approach.{k}") for k in APPROACH_POLICY},
                   "depth_bumper.margin_m": policy.value("depth_bumper.margin_m"),
                   "perception.state_hz": policy.value("perception.state_hz"),
                   "mission.radius_m": policy.value("mission.radius_m")},
        "self": None,
    }
    if due is not None:
        return cfg
    v_floor, w_floor = value("deadband.v_start_mps"), value("deadband.w_start_radps")
    resp = {k: value(f"response.{k}") for k in ("v_sign", "w_sign", "v_lo_cmd_mps", "v_lo_gain", "v_hi_cmd_mps",
                                                 "v_hi_gain", "w_lo_cmd_radps", "w_lo_gain", "w_hi_cmd_radps",
                                                 "w_hi_gain", "v_coast_s", "w_coast_s")}
    # behaviours cruise at the calibration's low level: a command whose speed was measured within the policy caps
    # (the real camera car moves at 14 x a small command: a fraction of the command cap would be too fast)
    v_cruise, w_cruise = resp["v_lo_cmd_mps"], resp["w_lo_cmd_radps"]
    cfg["self"] = {
        "floor": {"v_mps": v_floor, "w_radps": w_floor, "wheel_mps": value("deadband.wheel_start_mps")},
        "response": resp,
        "cruise": {"v_mps": v_cruise, "w_radps": w_cruise,
                   "v_achieved_mps": round(achieved(v_cruise, resp["v_lo_cmd_mps"], resp["v_lo_gain"],
                                                    resp["v_hi_cmd_mps"], resp["v_hi_gain"]), 4),
                   "w_achieved_radps": round(achieved(w_cruise, resp["w_lo_cmd_radps"], resp["w_lo_gain"],
                                                      resp["w_hi_cmd_radps"], resp["w_hi_gain"]), 4)},
        "floor_achieved": {"v_mps": round(achieved(v_floor, resp["v_lo_cmd_mps"], resp["v_lo_gain"],
                                                   resp["v_hi_cmd_mps"], resp["v_hi_gain"]), 4),
                           "w_radps": round(achieved(w_floor, resp["w_lo_cmd_radps"], resp["w_lo_gain"],
                                                     resp["w_hi_cmd_radps"], resp["w_hi_gain"]), 4)},
        "camera": {"height_m": value("camera.mount_z_m"), "pitch_down_deg": value("camera.pitch_down_deg"),
                   "roll_deg": value("camera.roll_deg"), "mount_x_m": value("camera.mount_x_m")},
        "motor_time_constant_s": value("drive.motor_time_constant_s"),
    }
    return cfg
