"""scripts/camera_home.py and `operator_tools.py camera-home <robot>` (A13): the only way back to a taught camera pose
epoch. Bad cases first: no texture, another scene, a camera off its mark, a reference that is not the taught one, a
camera that moved during the check, no policy; then the match that restores the epoch. The car's snapshot is replaced
here (operator_tools.take_snapshot); the emulated car runs it in the a13 self-check."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "hive_agent" / "test"))
import camera_home as ch  # noqa: E402
import operator_tools  # noqa: E402
from hive_agent.body import load_body  # noqa: E402
from hive_agent.skills import camera_pose  # noqa: E402
from hive_agent.teach import store  # noqa: E402
from teach_builders import area_entry, floor_entry  # noqa: E402

ROBOT = "camera_01"
TAUGHT = "20261202T120000Z-abc123"
OLDER = "20261201T120000Z-def456"
POLICY = ch.Policy(max_offset_px=4.0, min_matches=25)


def scene(seed=7, w=640, h=480):
    """A textured frame: random filled circles and rectangles on grey (a stand-in for the arena's walls and floor)."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for _ in range(160):
        colour = tuple(int(v) for v in rng.integers(0, 256, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), colour, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 40)), y + int(rng.integers(5, 40))), colour, -1)
    return img


def shifted(img, dx, dy):
    h, w = img.shape[:2]
    return cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REFLECT)


def png(img):
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------------ the match (bad cases first)


def test_bad_a_flat_frame_has_no_match():
    flat = np.full((480, 640, 3), 128, np.uint8)
    m = ch.match(flat, flat)
    assert (m.inliers, m.offset_px) == (0, None)
    passed, why = ch.judge(m, POLICY)
    assert not passed and "0 inlier" in why and "min_matches 25" in why


def test_bad_too_few_inliers_is_refused_and_still_names_the_measured_offset():
    # Phase A13 e: a camera 0.10 m off its mark is refused "with its offset", also when the inliers decide it.
    passed, why = ch.judge(ch.Match(11, 13, 40.5), POLICY)
    assert not passed and "offset 40.5 px" in why and "11 inlier" in why and "min_matches 25" in why, why


def test_bad_another_scene_is_refused():
    # Look-alike corners of another scene can pass the ratio test and even fit a homography (37 inliers here), but
    # not at the taught pixels: the offset refuses it
    m = ch.match(scene(7), scene(8))
    passed, why = ch.judge(m, POLICY)
    assert not passed and (m.inliers < POLICY.min_matches or m.offset_px > 50), (m, why)


# The offset is the p90 of the inliers' displacement: the shift plus ORB's keypoint noise (up to about 1 px at p90),
# the same measure the pilot's thresholds were taken with
@pytest.mark.parametrize("dx, dy", [(10, 0), (0, 8), (6, 6)])
def test_bad_a_camera_off_its_mark_is_refused_with_its_offset(dx, dy):
    m = ch.match(scene(), shifted(scene(), dx, dy))
    passed, why = ch.judge(m, POLICY)
    assert m.inliers >= POLICY.min_matches and np.hypot(dx, dy) <= m.offset_px <= np.hypot(dx, dy) + 1.5, m
    assert not passed and f"offset {m.offset_px:.1f} px" in why and "max_offset_px 4" in why


def test_the_same_view_matches():
    m = ch.match(scene(), scene())
    assert m.inliers >= 100 and m.offset_px < 0.5
    assert ch.judge(m, POLICY)[0]


def test_a_small_shift_is_measured_and_passes():
    m = ch.match(scene(), shifted(scene(), 2, 0))
    assert 2.0 <= m.offset_px <= 3.5, m
    assert ch.judge(m, POLICY)[0]


# ------------------------------------------------------------------ the tool


def arena_root(tmp_path):
    """A repo root: the fleets, robots/, and arena.laptop.yaml without its teach (written here)."""
    root = tmp_path / "repo"
    (root / "arena").mkdir(parents=True)
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    os.symlink(REPO / "robots", root / "robots")
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8").split("\n# ---- teach:")[0]
    (root / "arena" / "arena.laptop.yaml").write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    return root


def camera_topic():
    body = load_body(REPO / "robots", ROBOT, "laptop")
    return body.facts["camera.topic"].value


def teach_area(root, area_id, img, epoch=TAUGHT, taught_at="2026-12-02T12:00:00+00:00", sha=None, write_file=True):
    rel = f"runs/teach/laptop/{ROBOT}/{area_id}.png"
    data = png(img)
    if write_file:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    h, w = img.shape[:2]
    entry = area_entry(topic=camera_topic(), taught_at=taught_at, camera_epoch=epoch,
                       image={"width": w, "height": h, "path": rel, "sha256": sha or hashlib.sha256(data).hexdigest()},
                       polygon=((10, 10), (300, 10), (300, 200), (10, 200)))
    store.write_entry(root, "laptop", "areas", area_id, ROBOT, entry)


class Snap:
    """Stands in for the car: the frames it returns, one per call, and what happens to the epoch meanwhile."""

    def __init__(self, *frames, bump_runs=None):
        self.frames, self.calls, self.bump_runs = list(frames), 0, bump_runs

    def __call__(self, root, robot, profile, body, log_dir, environ):
        self.calls += 1
        if self.bump_runs is not None:   # an instance moved the car while the snapshot was taken
            camera_pose.bump(self.bump_runs, profile, robot, "a move during camera-home")
        return png(self.frames.pop(0))


class NoRead:
    def readline(self):
        raise AssertionError("stdin was read: camera-home moves nothing and asks for no go")


def home(root, snap, monkeypatch, *extra, environ=None):
    monkeypatch.setattr(operator_tools, "take_snapshot", snap)
    lines = []
    rc = operator_tools.main(["--root", str(root), "camera-home", ROBOT, *extra],
                             environ=environ if environ is not None else {"HIVE_FLEET": "laptop"},
                             stdin=NoRead(), write=lines.append)
    return rc, lines


def epoch(root):
    return camera_pose.read(root / "runs", "laptop", ROBOT)


def test_bad_a_camera_off_its_mark_is_refused_and_the_epoch_stays(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    teach_area(root, "work_area", scene())
    camera_pose.restore(root / "runs", "laptop", ROBOT, OLDER, "test")
    rc, lines = home(root, Snap(shifted(scene(), 12, 0)), monkeypatch)
    assert rc == 1 and lines[-1].startswith("camera-home: REFUSED:") and "offset 12." in lines[-1], lines
    assert "put camera_01 back on its mark" in lines[-1]
    assert epoch(root) == OLDER
    saved = list((root / "runs" / "camera_home" / "laptop" / ROBOT).glob("home_*.png"))
    assert len(saved) == 1   # the live frame is kept as the refusal's evidence


def test_bad_no_taught_reference_is_refused(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    teach_area(root, "work_area", scene(), epoch=None)     # taught before epochs: no reference
    snap = Snap(scene())
    rc, lines = home(root, snap, monkeypatch)
    assert rc == 1 and "no area or floor teach with a camera_epoch" in lines[-1] and snap.calls == 0
    assert epoch(root) is None


@pytest.mark.parametrize("change, words", [
    ({"sha": "0" * 64}, "sha256"),
    ({"write_file": False}, "is missing"),
])
def test_bad_a_reference_that_is_not_the_taught_image_is_refused(tmp_path, monkeypatch, change, words):
    root = arena_root(tmp_path)
    teach_area(root, "work_area", scene(), **change)
    snap = Snap(scene())
    rc, lines = home(root, snap, monkeypatch)
    assert rc == 1 and words in lines[-1] and snap.calls == 0 and epoch(root) is None


def test_bad_a_live_frame_of_another_size_is_refused(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    teach_area(root, "work_area", scene())
    rc, lines = home(root, Snap(scene(w=320, h=240)), monkeypatch)
    assert rc == 1 and "320x240" in lines[-1] and "640x480" in lines[-1] and epoch(root) is None


def test_bad_a_camera_that_moved_during_the_check_is_refused(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    teach_area(root, "work_area", scene())
    rc, lines = home(root, Snap(scene(), bump_runs=root / "runs"), monkeypatch)
    assert rc == 1 and "moved during" in lines[-1]
    assert epoch(root) not in (None, TAUGHT)


def test_bad_no_policy_on_the_profile_is_refused(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    path = root / "arena" / "arena.laptop.yaml"
    text = path.read_text(encoding="utf-8")
    start = text.index("\n  camera_home:")
    end = text.index("\n", start + 1)
    path.write_text(text[:start] + text[end:], encoding="utf-8")
    teach_area(root, "work_area", scene())
    snap = Snap(scene())
    rc, lines = home(root, snap, monkeypatch)
    assert rc == 1 and "perception.camera_home" in lines[-1] and snap.calls == 0 and epoch(root) is None


def test_bad_no_profile_is_refused(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    rc, lines = home(root, Snap(scene()), monkeypatch, environ={})
    assert rc == 1 and "HIVE_FLEET" in lines[-1]


def test_a_matching_view_restores_the_newest_taught_epoch(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    teach_area(root, "pickup_zone", scene(9), epoch=OLDER, taught_at="2026-12-01T12:00:00+00:00")
    teach_area(root, "work_area", scene(), epoch=TAUGHT, taught_at="2026-12-02T12:00:00+00:00")
    camera_pose.bump(root / "runs", "laptop", ROBOT, "moved")
    out = tmp_path / "home.json"
    rc, lines = home(root, Snap(shifted(scene(), 1, 0)), monkeypatch, "--out", str(out))
    assert rc == 0 and lines[-1].startswith(f"camera-home {ROBOT}: PASS"), lines
    assert epoch(root) == TAUGHT
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"] == "PASS" and doc["reference"]["what"] == "area work_area" and doc["epoch"] == TAUGHT
    assert doc["inliers"] >= 25 and doc["offset_px"] <= 4.0 and doc["max_offset_px"] == 4.0
    why = json.loads((root / "runs" / "camera_pose" / "laptop" / f"{ROBOT}.json").read_text())["why"]
    assert "camera-home PASS" in why


def test_a_floor_teach_is_a_reference_too(tmp_path, monkeypatch):
    root = arena_root(tmp_path)
    rel = f"runs/teach/laptop/{ROBOT}/floor.png"
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_bytes(png(scene()))
    entry = floor_entry(topic=camera_topic(), camera_epoch=TAUGHT,
                        image={"width": 640, "height": 480, "path": rel,
                               "sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest()})
    store.write_floor(root, "laptop", ROBOT, entry)
    rc, lines = home(root, Snap(scene()), monkeypatch)
    assert rc == 0 and epoch(root) == TAUGHT and "floor" in lines[-1]


def test_camera_home_never_moves_or_reads_truth():
    src = (REPO / "scripts" / "camera_home.py").read_text(encoding="utf-8")
    for word in ("timed_move", "nav_goal", "cmd_vel", "emu_ctl", "hive_car_emulator", '"truth"'):
        assert word not in src, word
