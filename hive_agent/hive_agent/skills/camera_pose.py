"""The camera pose epoch (A13): which pose a robot's camera stands in, as far as the agent on this machine knows.

A camera teach entry (an area's polygon, a floor homography) holds only where the camera stood when it was taught,
so it records the epoch it was taught in (camera_epoch) and holds only while the camera is still in that epoch.

What starts a new epoch: every motion primitive the agent sends to a body with a camera sensor, before it is sent
(base.run_primitive: a timed_move with v or w non-zero, a nav_goal). What does not: the stop (an estop) and a zero
move. What is not seen: teleop, a hand move, an emulator set_pose; after one, the operator runs
`scripts/operator_tools.py camera-home <robot>`. That is the only way back to a taught epoch: it restores one only
after a fresh snapshot matches the teach's reference image (scripts/camera_home.py).

The epoch lives in <runs_dir>/camera_pose/<profile>/<robot_id>.json ({epoch, set_at, why}), written atomically and
read by every instance and tool on this machine (runs/ is the repo's, gitignored). A missing or unreadable file, or
a malformed epoch, is an unknown epoch: it holds for nothing."""
import json
import os
import re
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path

CAMERA_MOVED = "camera_moved"
TOKEN_PATTERN = r"^\d{8}T\d{6}Z-[0-9a-f]{6}$"
_TOKEN = re.compile(TOKEN_PATTERN)


def is_token(value):
    return isinstance(value, str) and _TOKEN.fullmatch(value) is not None


def new_token(now=None):
    """<UTC stamp>-<6 hex>: sortable by time, distinct within a second."""
    now = now or datetime.now(timezone.utc)
    return f"{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def path_of(runs_dir, profile, robot_id):
    return Path(runs_dir) / "camera_pose" / profile / f"{robot_id}.json"


def read(runs_dir, profile, robot_id):
    """The robot's current epoch, None when it is unknown (no file, unreadable, malformed)."""
    try:
        doc = json.loads(path_of(runs_dir, profile, robot_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    epoch = doc.get("epoch") if isinstance(doc, dict) else None
    return epoch if is_token(epoch) else None


def _write(runs_dir, profile, robot_id, epoch, why):
    path = path_of(runs_dir, profile, robot_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"epoch": epoch, "set_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "why": why}
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{robot_id}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return epoch


def bump(runs_dir, profile, robot_id, why):
    """Start a new epoch (the camera is about to move or moved); the new token."""
    return _write(runs_dir, profile, robot_id, new_token(), why)


def current_or_new(runs_dir, profile, robot_id, why="first camera teach"):
    """The epoch a teach records: the current one, or a new one when it is unknown."""
    epoch = read(runs_dir, profile, robot_id)
    return epoch if epoch is not None else bump(runs_dir, profile, robot_id, why)


def restore(runs_dir, profile, robot_id, epoch, why):
    """Set a taught epoch again (camera-home PASS only). ValueError for anything but a token."""
    if not is_token(epoch):
        raise ValueError(f"not a camera pose epoch: {epoch!r}")
    return _write(runs_dir, profile, robot_id, epoch, why)


def has_camera(body):
    """True when the body has a camera sensor (known topic or not: its motion moves the camera either way)."""
    return any(sensor.get("kind") == "camera" for sensor in body.summary()["sensors"])


def holds(taught, current):
    """A teach entry's camera_epoch holds only when both it and the current epoch are known and equal."""
    return taught is not None and current is not None and taught == current


def moved_message(what, taught, current, robot_id):
    """Why `what` (a teach entry) does not hold in the current epoch, and what the operator does about it."""
    home = f"put {robot_id} back on its mark and run scripts/operator_tools.py camera-home {robot_id}"
    if taught is None:
        return f"{what} was taught before camera pose epochs (no camera_epoch): teach it again"
    if current is None:
        return f"{robot_id}'s camera pose epoch is unknown (no runs/camera_pose file): {home}"
    return f"{what} was taught in camera pose epoch {taught}, {robot_id}'s camera is in {current}: {home}"
