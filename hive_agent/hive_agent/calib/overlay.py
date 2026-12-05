"""robots/<id>.self.yaml (hive.body-self.v1): build, check and write a calibration's overlay; when one is due (B3).

A calibration writes every value it measured as a self_measured fact (method, data = its raw data file under
runs/calib/<id>/<stamp>/, date, by = the robot whose sensor measured it) plus body_digest, the digest of the body it
measured (loader.load_body(..., with_self=False)). write_self refuses unless the new overlay validates and the
whole body still loads with it, checked on a copy of robots/ and arena/policy.yaml, then replaces the file by
rename (never a half-written file).

calibration_due(...) -> None when the overlay is good for a mission, else why it must be measured again:
absent, measured on the other profile, from another body_digest, older than calibration.max_age_h, or lacking a
value the behaviours read (REQUIRED_KEYS).
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import tempfile
from pathlib import Path

import yaml

from hive_agent.body import loader, schema

# What a calibration must have measured before a behaviour runs on it (scripts/calibrate.py writes all of them;
# drive.motor_time_constant_s too when a step fits a first-order lag, which the real camera car's VO did not allow).
REQUIRED_KEYS = (
    "deadband.v_start_mps", "deadband.w_start_radps", "deadband.wheel_start_mps",
    "camera.mount_x_m", "camera.mount_z_m", "camera.pitch_down_deg", "camera.roll_deg",
    "response.v_sign", "response.w_sign",
    "response.v_lo_cmd_mps", "response.v_lo_gain", "response.v_hi_cmd_mps", "response.v_hi_gain",
    "response.w_lo_cmd_radps", "response.w_lo_gain", "response.w_hi_cmd_radps", "response.w_hi_gain",
    "response.v_coast_s", "response.w_coast_s",
)
# What calibrate writes when it can (a step fits a first-order lag); not needed before a behaviour runs.
OPTIONAL_KEYS = ("drive.motor_time_constant_s",)
MEASURED_KEYS = REQUIRED_KEYS + OPTIONAL_KEYS
# B5: what a lidar body's calibration (scripts/calibrate.py on its ICP odometry) must have measured before its nav
# stack runs on it: the drive's response as above, and the lidar's mount instead of the camera's.
LIDAR_REQUIRED_KEYS = tuple(k for k in REQUIRED_KEYS if not k.startswith("camera.")) + (
    "lidar.mount_x_m", "lidar.mount_y_m", "lidar.mount_yaw_rad")


class OverlayError(ValueError):
    """An overlay that must not be written; the message names every problem."""


def now_iso() -> str:
    """The current time, ISO 8601 with a UTC offset (B0: a self_measured date carries one)."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def self_fact(value, method: str, data: str, date: str, by: str) -> dict:
    """One self_measured fact {value, evidence}."""
    return {"value": value, "evidence": {"class": "self_measured", "method": method, "data": data, "date": date,
                                         "by": by}}


def build(robot_id: str, profile: str, body_digest: str, facts: dict) -> dict:
    """The overlay document: facts maps fact key -> self_fact(...)."""
    return {"schema": schema.SELF_SCHEMA, "robot_id": robot_id, "profile": profile, "body_digest": body_digest,
            "facts": {key: facts[key] for key in sorted(facts, key=schema._ORDER.get)}}


def render(doc: dict) -> str:
    head = ("# Self-measured overlay (hive.body-self.v1), written by scripts/calibrate.py (B3): every value was measured\n"
            "# by the robot's own sensors; raw data under runs/calib/. Gitignored, never edited by hand.\n")
    return head + yaml.safe_dump(doc, sort_keys=False, default_flow_style=False, allow_unicode=True, width=4096)


def write_self(root, robot_id: str, doc: dict) -> Path:
    """Write robots/<robot_id>.self.yaml after the checks of the module doc. Raises OverlayError."""
    root = Path(root)
    model, problems = schema.validate_file(doc, "self", robot_id)
    if problems:
        raise OverlayError(f"{robot_id}: the self overlay is refused: " + "; ".join(problems))
    text = render(doc)
    with tempfile.TemporaryDirectory(prefix="hive-self-") as tmp:
        tmp = Path(tmp)
        shutil.copytree(root / "robots", tmp / "robots")
        (tmp / "arena").mkdir()
        shutil.copy2(root / "arena" / "policy.yaml", tmp / "arena" / "policy.yaml")
        (tmp / "robots" / loader.file_name(robot_id, "self")).write_text(text, encoding="utf-8")
        try:
            loader.load_body(tmp / "robots", robot_id, doc["profile"])
        except loader.BodyLoadError as exc:
            raise OverlayError(f"{robot_id}: the body does not load with the new self overlay: {exc}; "
                               + "; ".join(f"{label}: {p}" for label, p in exc.problems)) from exc
    target = root / "robots" / loader.file_name(robot_id, "self")
    fd, part = tempfile.mkstemp(prefix=target.name + ".", suffix=".part", dir=target.parent)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(part, target)
    return target


def read_self(root, robot_id: str) -> dict | None:
    """The parsed robots/<robot_id>.self.yaml, None when absent."""
    path = Path(root) / "robots" / loader.file_name(robot_id, "self")
    if not path.exists():
        return None
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _age_h(date: str, now: dt.datetime) -> float | None:
    try:
        when = dt.datetime.fromisoformat(date)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        return None
    return (now - when).total_seconds() / 3600.0


def calibration_due(doc: dict | None, base_digest: str, profile: str, max_age_h: float,
                    now: dt.datetime | None = None, required: tuple = REQUIRED_KEYS) -> str | None:
    """None when the overlay is good for a mission on this profile and body, else the reason it is due. required:
    the keys the body's calibration must hold (REQUIRED_KEYS for a camera body, LIDAR_REQUIRED_KEYS for a lidar one)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if doc is None:
        return "no calibration: robots/<id>.self.yaml is absent"
    if doc.get("profile") != profile:
        return f"calibrated on profile {doc.get('profile')!r}, this is {profile!r}"
    if doc.get("body_digest") != base_digest:
        return (f"calibrated on another body (body_digest {str(doc.get('body_digest'))[:12]}, now "
                f"{base_digest[:12]})")
    facts = doc.get("facts") or {}
    missing = [key for key in required if (facts.get(key) or {}).get("value") is None]
    if missing:
        return f"the calibration lacks {', '.join(missing)}"
    ages = [_age_h(((facts[key] or {}).get("evidence") or {}).get("date"), now) for key in required]
    if any(age is None for age in ages):
        return "a calibration value has no date with a UTC offset"
    oldest = max(ages)
    if oldest > max_age_h:
        return f"the calibration is {oldest:.1f} h old, older than calibration.max_age_h {max_age_h:g} h (policy)"
    return None
