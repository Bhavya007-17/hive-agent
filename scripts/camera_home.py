#!/usr/bin/env python3
"""camera-home (A13): the only way back to a taught camera pose epoch (hive_agent/hive_agent/skills/camera_pose.py),
run as `scripts/operator_tools.py camera-home <robot>` once the operator has put the car back on its mark.

The reference is the newest (taught_at) area or floor teach of the robot that records a camera_epoch, read from the
snapshot it was taught on (its path, sha256 and size as taught). One fresh snapshot matches it when ORB features
(ORB_FEATURES a frame), paired by Lowe's ratio test (RATIO), give a RANSAC homography (RANSAC_PX reprojection
threshold) with at least perception.camera_home.min_matches inliers, and the OFFSET_PERCENTILE percentile of the
inliers' displacement (live minus reference pixel) is at most perception.camera_home.max_offset_px. A camera back on
its mark shows the same scene at the same pixels; one moved aside shows it shifted (the A13 pilot: 0.9-1.7 px back
on the mark, 5-9 px for 1 cm aside, 32-54 px for 10 cm). Only a match restores the reference's epoch, and only when
the epoch did not change while the check ran (an instance moving the car meanwhile). Nothing here moves the car."""
import dataclasses
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "hive_agent") not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, str(ROOT / "hive_agent"))
from hive_agent.skills import camera_pose  # noqa: E402

ORB_FEATURES = 2000
RATIO = 0.75
RANSAC_PX = 3.0
OFFSET_PERCENTILE = 90


class HomeError(Exception):
    """The check cannot run (no policy, no reference, a frame that is not the taught one): nothing restored."""


@dataclasses.dataclass(frozen=True)
class Policy:
    max_offset_px: float
    min_matches: int


@dataclasses.dataclass(frozen=True)
class Match:
    inliers: int
    matches: int
    offset_px: float | None   # the OFFSET_PERCENTILE displacement of the inliers; None without a homography


@dataclasses.dataclass(frozen=True)
class Reference:
    what: str          # "area <id>" or "floor"
    path: str          # the taught snapshot, relative to the repo root
    sha256: str
    width: int
    height: int
    epoch: str
    taught_at: str
    sensor: str
    topic: str


def match(reference_bgr, live_bgr):
    """The Match of a live frame against the reference frame."""
    orb = cv2.ORB_create(nfeatures=ORB_FEATURES)
    kp_ref, d_ref = orb.detectAndCompute(cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY), None)
    kp_live, d_live = orb.detectAndCompute(cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY), None)
    if d_ref is None or d_live is None or len(kp_ref) < 2 or len(kp_live) < 2:
        return Match(0, 0, None)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d_ref, d_live, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < 4:
        return Match(0, len(good), None)
    src = np.float32([kp_ref[m.queryIdx].pt for m in good])
    dst = np.float32([kp_live[m.trainIdx].pt for m in good])
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
    if h is None or mask is None or not mask.any():
        return Match(0, len(good), None)
    inlier = mask.ravel().astype(bool)
    shift = np.linalg.norm(dst[inlier] - src[inlier], axis=1)
    return Match(int(inlier.sum()), len(good), float(np.percentile(shift, OFFSET_PERCENTILE)))


def judge(m, policy):
    """(passed, why) of a Match under the policy."""
    if m.inliers < policy.min_matches or m.offset_px is None:
        measured = "no homography" if m.offset_px is None else f"offset {m.offset_px:.1f} px"
        return False, (f"{measured} from {m.inliers} inlier(s) of {m.matches} feature matches, under min_matches "
                       f"{policy.min_matches}: the live frame is not the taught scene")
    text = f"offset {m.offset_px:.1f} px (p{OFFSET_PERCENTILE} of {m.inliers} inliers of {m.matches} matches)"
    if m.offset_px > policy.max_offset_px:
        return False, f"{text} above max_offset_px {policy.max_offset_px:g}"
    return True, f"{text} within max_offset_px {policy.max_offset_px:g}"


def _taught_at(what, entry):
    try:
        return datetime.fromisoformat(entry.taught_at)
    except ValueError:
        raise HomeError(f"the {what} teach's taught_at {entry.taught_at!r} is not an ISO time") from None


def reference(view, robot_id):
    """The newest area or floor teach of robot_id that records a camera_epoch; HomeError when there is none."""
    entries = [(f"area {area_id}", e) for area_id, e in sorted(view.teach.areas_of(robot_id).items())]
    floor = view.teach.floor(robot_id)
    if floor is not None:
        entries.append(("floor", floor))
    entries = [(what, e) for what, e in entries if e.camera_epoch is not None]
    if not entries:
        raise HomeError(f"{robot_id} has no area or floor teach with a camera_epoch: nothing taught to home to "
                        f"(teach an area again)")
    what, e = max(entries, key=lambda item: _taught_at(*item))
    return Reference(what, e.image.path, e.image.sha256, e.image.width, e.image.height, e.camera_epoch, e.taught_at,
                     e.sensor, e.topic)


def _decode(data, what):
    bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HomeError(f"{what} is not an image")
    return bgr


def reference_image(root, ref):
    """The reference's BGR frame, checked against its teach (file present, sha256, size); HomeError otherwise."""
    path = Path(root) / ref.path
    if not path.is_file():
        raise HomeError(f"the {ref.what} snapshot {ref.path} is missing: nothing taught to compare with")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ref.sha256:
        raise HomeError(f"the {ref.what} snapshot {ref.path} does not match its taught sha256: not the taught image")
    bgr = _decode(data, ref.path)
    if bgr.shape[:2] != (ref.height, ref.width):
        raise HomeError(f"the {ref.what} snapshot {ref.path} is {bgr.shape[1]}x{bgr.shape[0]}, taught "
                        f"{ref.width}x{ref.height}")
    return bgr


def camera_of(body):
    """(sensor id, topic) of the body's first camera with a known topic and type; HomeError without one."""
    for sensor in body.summary()["sensors"]:
        if sensor["kind"] != "camera":
            continue
        sid = sensor["id"]
        topic, mtype = body.facts.get(f"{sid}.topic"), body.facts.get(f"{sid}.type")
        if topic is not None and mtype is not None and topic.known and mtype.known:
            return sid, topic.value
    raise HomeError(f"{body.robot_id} has no camera with a known topic and type in its body")


def home(root, profile, robot_id, body, view, snapshot, runs_dir, log_dir):
    """Check robot_id's camera against its newest taught reference and restore that epoch on a match.
    snapshot() returns the PNG bytes of one fresh frame; the frame is kept in log_dir. Returns the result doc
    (verdict PASS or REFUSED, and why); HomeError when the check cannot run (nothing restored)."""
    section = view.perception.camera_home
    if section is None:
        raise HomeError(f"arena.{profile}.yaml has no perception.camera_home: camera-home is not set up on this profile")
    policy = Policy(float(section.max_offset_px), int(section.min_matches))
    if "snapshot" not in body.primitives:
        raise HomeError(f"{robot_id}'s body has no snapshot primitive")
    sid, topic = camera_of(body)
    ref = reference(view, robot_id)
    if (ref.sensor, ref.topic) != (sid, topic):
        raise HomeError(f"the {ref.what} teach is on {ref.sensor} {ref.topic}, the body's camera is {sid} {topic}")
    ref_bgr = reference_image(root, ref)
    before = camera_pose.read(runs_dir, profile, robot_id)
    data = snapshot()
    after = camera_pose.read(runs_dir, profile, robot_id)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    live_path = Path(log_dir) / f"home_{stamp}.png"
    live_path.write_bytes(data)
    if after != before:
        raise HomeError(f"{robot_id}'s camera moved during the check (its camera pose epoch changed): stop what moves "
                        f"it and run camera-home again")
    live = _decode(data, "the live snapshot")
    if live.shape[:2] != ref_bgr.shape[:2]:
        raise HomeError(f"the live snapshot is {live.shape[1]}x{live.shape[0]}, the {ref.what} reference "
                        f"{ref.width}x{ref.height}: not the taught camera setup")
    m = match(ref_bgr, live)
    passed, why = judge(m, policy)
    doc = {"robot": robot_id, "profile": profile, "epoch": ref.epoch, "epoch_before": before,
           "reference": dataclasses.asdict(ref), "live": str(live_path), "inliers": m.inliers, "matches": m.matches,
           "offset_px": m.offset_px, "max_offset_px": policy.max_offset_px, "min_matches": policy.min_matches}
    if not passed:
        return {**doc, "verdict": "REFUSED", "why": f"{why}: put {robot_id} back on its mark and run it again"}
    if camera_pose.read(runs_dir, profile, robot_id) != before:
        raise HomeError(f"{robot_id}'s camera moved during the check (its camera pose epoch changed): stop what moves "
                        f"it and run camera-home again")
    camera_pose.restore(runs_dir, profile, robot_id, ref.epoch, f"camera-home PASS against {ref.what}: {why}")
    return {**doc, "verdict": "PASS", "why": why}
