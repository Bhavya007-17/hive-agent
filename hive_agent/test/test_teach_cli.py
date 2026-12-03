"""`hive-agent teach route|area|place` with a fake car client, in a temp copy of robots/, the fleet files and the
laptop arena. Refusals first: a robot without the sensor, an unknown id, a region too small, a moving baseline, a
polygon outside the image, a missing answer, a place off localization or off its map; then the entries written."""
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from hive_agent.act.agenticros import MissionResult
from hive_agent.knowledge import cli as kcli
from hive_agent.skills import camera_pose, floor, scan_classify as sc
from hive_agent.teach import cli, store
from teach_builders import FLOOR_XY, floor_project

REPO = Path(__file__).resolve().parents[2]
LIDAR, CAMERA, GRIPPER = "lidar_01", "camera_01", "gripper_01"
N = 360
# the root fixture copies this profile's perception: teach reads baseline_scans new scans for a route baseline
BASELINE_SCANS = yaml.safe_load((REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8"))[
    "perception"]["scan_route"]["baseline_scans"]


def scan_msg(k, closer=None, fill=1.5):
    ranges = [fill] * N
    for i, v in (closer or {}).items():
        ranges[i] = v
    return {"header": {"stamp": {"sec": 1000 + k, "nanosec": 0}, "frame_id": "laser"}, "angle_min": -math.pi,
            "angle_max": math.pi, "angle_increment": 2 * math.pi / N, "range_min": 0.15, "range_max": 12.0,
            "ranges": ranges, "intensities": [47.0] * N}


def png(w=320, h=240, red_at=None):
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    if red_at:
        x, y = red_at
        img[y:y + 12, x:x + 12] = (35, 30, 215)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


class FakeCar:
    def __init__(self, scans=None, image=None):
        self.scans = list(scans or [scan_msg(k) for k in range(20)])
        self.image = image or png()
        self.reads = []

    def factory(self, *_args):
        car = self

        @contextlib.asynccontextmanager
        async def session():
            yield car
        return session

    async def read(self, topic, mtype, timeout_ms):
        self.reads.append((topic, mtype, timeout_ms))
        # the last scan stays the latest message, like a topic that stopped publishing
        return SimpleNamespace(message=self.scans.pop(0) if len(self.scans) > 1 else self.scans[0], truncated=False)

    async def snapshot(self, *, timeout_ms=10000):
        return SimpleNamespace(data=self.image, width=320, height=240, mime_type="image/png", topic="/camera/raw")


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "repo"
    shutil.copytree(REPO / "robots", r / "robots")
    (r / "arena").mkdir()
    text = (REPO / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    (r / "arena" / "arena.laptop.yaml").write_text(text.split("\n# ---- teach:")[0].rstrip("\n") + "\n",
                                                    encoding="utf-8")
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, r / name)
    return r


def run(root, argv, car):
    out, err = io.StringIO(), io.StringIO()
    code = cli.main(["--root", str(root)] + argv, environ={"HIVE_FLEET": "laptop"}, car_factory=car.factory,
                    out=out, err=err, interactive=False)
    return code, out.getvalue(), err.getvalue()


# ------------------------------------------------------------------ refusals


@pytest.mark.parametrize("argv, expect", [
    (["route", GRIPPER, "pickup_corridor", "--plot-only"], "no lidar sensor"),
    (["route", LIDAR, "back_corridor", "--plot-only"], "not a route id"),
    (["route", LIDAR, "pickup_corridor"], "give --bearing"),
    (["route", LIDAR, "pickup_corridor", "--bearing", "10.2", "10.7", "--distance", "0.5", "2"], "beams"),
    (["area", GRIPPER, "work_area", "--snapshot-only"], "no camera sensor"),
    (["area", CAMERA, "kitchen", "--snapshot-only"], "not a zone id"),
    (["area", CAMERA, "work_area"], "give --polygon"),
    (["area", CAMERA, "work_area", "--polygon", "1,1 400,1 1,100"], "outside"),
    (["area", CAMERA, "work_area", "--polygon", "1,1 2,x"], "polygon"),
    (["place", CAMERA, "dropoff_zone"], "not slam"),
    (["place", LIDAR, "kitchen"], "not a zone id"),
])
def test_refused(root, argv, expect):
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    code, out, err = run(root, argv, FakeCar())
    assert code != 0, out
    assert expect in err, err
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_a_moving_baseline_is_refused(root):
    scans = [scan_msg(0)] + [scan_msg(k, {200: 1.0, 201: 1.0, 202: 1.0, 203: 1.0} if k % 2 else None)
                             for k in range(1, BASELINE_SCANS + 3)]
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       FakeCar(scans))
    assert code == 1 and "baseline" in err, err


def test_a_baseline_flickering_past_the_far_edge_is_refused(root):
    # 1.5 (in the 0.5-2 m band) and 2.5 (beyond it): a 2.5 m median would count every 1.5 m return as closer
    scans = [scan_msg(0)] + [scan_msg(k, {200: 2.5, 201: 2.5, 202: 2.5, 203: 2.5} if k % 2 else None)
                             for k in range(1, BASELINE_SCANS + 3)]
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       FakeCar(scans))
    assert code == 1 and "not stable" in err, err


def test_a_baseline_flickering_nearer_than_the_region_is_taught(root):
    # a static edge (A10: post_1 seen from lidar_01's parking pose) at 0.3 m, closer than the 0.5-2 m band, and the
    # wall behind it at 1.5 m: no return in the band can be closer than 0.3 m, so the flicker never counts
    scans = [scan_msg(0)] + [scan_msg(k, {200: 0.3, 201: 0.3} if k % 2 else None)
                             for k in range(1, BASELINE_SCANS + 3)]
    code, out, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                         FakeCar(scans))
    assert code == 0, err
    assert "baseline self-check: clear" in out


def test_a_baseline_flickering_wholly_beyond_the_far_edge_is_taught(root):
    # A10 pilot 19: from lidar_01's parking pose one beam grazes the parked gripper car's corner at 2.05 m and the
    # wall behind it at 2.8 m, both beyond the 0.69-1.82 m band. Here 2.15 and 2.8 beyond the 0.5-2 m band (margin
    # 0.1): no return beyond the band ever counts, and either baseline counts every return in the band as closer
    scans = [scan_msg(0)] + [scan_msg(k, {200: 2.15, 201: 2.15} if k % 2 else {200: 2.8, 201: 2.8})
                             for k in range(1, BASELINE_SCANS + 3)]
    code, out, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                         FakeCar(scans))
    assert code == 0, err
    assert "baseline self-check: clear" in out


def test_a_baseline_flickering_just_past_the_far_edge_is_refused(root):
    # 1.95 is in the band and 2.5 beyond it: a 2.5 m baseline would count a static 1.95 m return as closer
    scans = [scan_msg(0)] + [scan_msg(k, {200: 1.95, 201: 1.95} if k % 2 else {200: 2.5, 201: 2.5})
                             for k in range(1, BASELINE_SCANS + 3)]
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       FakeCar(scans))
    assert code == 1 and "not stable" in err, err


def test_a_gappy_wall_gets_its_baseline_from_baseline_scans_scans(root):
    # A10: the A1 driver's angle binning leaves about a quarter of the bins +inf in each scan (DECISIONS A0E).
    # Beams 200-203 miss the wall in 3 of the first 5 scans: over 5 scans they would get no baseline (None), and a
    # None beam counts every return in the band as closer, so the clear corridor would read blocked
    assert BASELINE_SCANS >= 7
    gap = {i: math.inf for i in range(200, 204)}
    scans = [scan_msg(0)] + [scan_msg(k, gap if k <= 3 else None) for k in range(1, BASELINE_SCANS + 1)]
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       FakeCar(scans))
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.route("pickup_corridor", LIDAR)
    assert entry.baseline_scans == BASELINE_SCANS
    assert all(b == pytest.approx(1.5) for b in entry.baseline_m), entry.baseline_m


# A11 run 1, live: from lidar_01's parking pose wall beams (x a return, . +inf from the driver's binning) of the
# 15 baseline scans of pickup_corridor
A11_GAPS = ".x...xx..xxxx.."


def a11_gappy_scans(beams=range(200, 206)):
    pattern = (A11_GAPS * 2)[:BASELINE_SCANS]
    gap = {i: math.inf for i in beams}
    return [scan_msg(0)] + [scan_msg(k, None if pattern[k - 1] == "x" else gap) for k in range(1, BASELINE_SCANS + 1)]


def test_a_wall_seen_in_fewer_than_half_the_baseline_scans_keeps_its_baseline(root):
    # A11 run 1: those beams returned in 7 of 15 scans, got a None baseline and voted the clear corridor blocked
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       FakeCar(a11_gappy_scans()))
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.route("pickup_corridor", LIDAR)
    assert all(b == pytest.approx(1.5) for b in entry.baseline_m), entry.baseline_m
    params = store.load_view(root, "laptop").perception.scan_route
    live = [scan_msg(100 + k) for k in range(params.scans)]  # the wall back in every beam
    assert sc.classify(live, entry, params).status == "clear"


def test_the_baseline_self_check_judges_every_baseline_scan(root, monkeypatch):
    # falsification of the self-check: the A4 rule (None when fewer than half the scans returned) patched back in.
    # The first `scans` baseline scans classify clear (1 vote); later ones vote blocked against their own baseline
    def a4_baseline_of(values_per_scan, beams):
        need = math.ceil(len(values_per_scan) / 2)
        out = []
        for i in beams:
            finite = [v[i] for v in values_per_scan if v[i] is not None]
            out.append(sorted(finite)[len(finite) // 2] if len(finite) >= need else None)
        return tuple(out)

    monkeypatch.setattr(sc, "baseline_of", a4_baseline_of)
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       FakeCar(a11_gappy_scans()))
    assert code == 1 and "baseline self-check" in err and "closer than their own baseline" in err, err
    assert store.load_view(root, "laptop").teach.route("pickup_corridor", LIDAR) is None


def test_stale_baseline_scans_are_refused(root):
    scans = [scan_msg(0)] + [scan_msg(3)] * 6
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2",
                              "--timeout-ms", "300"], FakeCar(scans))
    assert code == 1 and "stale" in err and "no message newer than stamp (1003, 0)" in err, err


def test_the_baseline_reads_past_a_repeated_latest_message(root):
    # AgenticROS returns the latest message: reads within one period repeat it (seen on the emulated lidar)
    scans = [scan_msg(k // 2) for k in range(2 * BASELINE_SCANS + 4)]
    car = FakeCar(scans)
    code, _, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5", "2"],
                       car)
    assert code == 0, err
    record = json.loads((root / store.load_view(root, "laptop").teach.route("pickup_corridor", LIDAR).record)
                        .read_text(encoding="utf-8"))
    assert [m["header"]["stamp"]["sec"] for m in record["scans"]] == list(range(1001, 1001 + BASELINE_SCANS))


# ------------------------------------------------------------------ writes


def test_route_plot_only_writes_the_polar_png_and_nothing_else(root):
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    code, out, _ = run(root, ["route", LIDAR, "pickup_corridor", "--plot-only"], FakeCar())
    assert code == 0
    pngs = list((root / "runs" / "teach" / "laptop" / LIDAR).glob("pickup_corridor_*.png"))
    assert len(pngs) == 1 and cv2.imread(str(pngs[0])) is not None
    assert "--bearing" in out
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_route_is_taught_with_a_baseline_scans_baseline(root):
    car = FakeCar()
    code, out, err = run(root, ["route", LIDAR, "pickup_corridor", "--bearing", "15", "30", "--distance", "0.5",
                                "2"], car)
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.route("pickup_corridor", LIDAR)
    assert entry.profile == "laptop" and entry.evidence == "emulated" and entry.baseline_scans == BASELINE_SCANS
    assert entry.beams == tuple(range(195, 211)) and all(b == pytest.approx(1.5) for b in entry.baseline_m)
    assert len(car.reads) == BASELINE_SCANS + 1 and car.reads[0][0] == "/scan"
    record = json.loads((root / entry.record).read_text(encoding="utf-8"))
    assert len(record["scans"]) == BASELINE_SCANS
    assert "baseline self-check: clear" in out


def test_area_snapshot_then_polygon_from_the_saved_snapshot(root):
    code, out, _ = run(root, ["area", CAMERA, "work_area", "--snapshot-only"], FakeCar(image=png(red_at=(100, 100))))
    assert code == 0
    snap = [p for p in (root / "runs" / "teach" / "laptop" / CAMERA).glob("work_area_*.png")
            if not p.name.endswith((".grid.png", ".polygon.png"))]
    assert len(snap) == 1 and "--polygon" in out
    grid = list((root / "runs" / "teach" / "laptop" / CAMERA).glob("work_area_*.grid.png"))
    assert len(grid) == 1
    car = FakeCar(image=b"not used")
    code, out, err = run(root, ["area", CAMERA, "work_area", "--snapshot", str(snap[0]),
                                "--polygon", "10,10 300,10 300,200 10,200"], car)
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.area("work_area", CAMERA)
    assert entry.polygon_px[2] == (300.0, 200.0) and entry.image.width == 320
    assert entry.image.path.startswith("runs/teach/laptop/")
    assert "min blob" in out


# ------------------------------------------------------------------ the camera pose epoch of a camera teach (A13)

POLYGON = "10,10 300,10 300,200 10,200"


def epoch_now(root):
    return camera_pose.read(root / "runs", "laptop", CAMERA)


def snapshot_only(root, what="work_area"):
    argv = ["area", CAMERA, what, "--snapshot-only"] if what != "floor" else ["floor", CAMERA, "--snapshot-only"]
    code, out, err = run(root, argv, FakeCar(image=png(red_at=(100, 100))) if what != "floor" else floor_car())
    assert code == 0, err
    teach_dir = root / "runs" / "teach" / "laptop" / CAMERA
    return [p for p in teach_dir.glob(f"{what}_*.png") if p.name.count(".") == 1][0]


class MovedCar(FakeCar):
    """The car moves while its snapshot is taken (an agent timed_move: a new camera pose epoch)."""

    def __init__(self, root, **kw):
        super().__init__(**kw)
        self.root = root

    async def snapshot(self, *, timeout_ms=10000):
        camera_pose.bump(self.root / "runs", "laptop", CAMERA, "test: moved during the snapshot")
        return await super().snapshot(timeout_ms=timeout_ms)


def test_a_snapshot_taken_while_the_camera_moved_is_refused(root):
    code, out, err = run(root, ["area", CAMERA, "work_area", "--polygon", POLYGON], MovedCar(root, image=png()))
    assert code == 1 and "camera moved during the snapshot" in err, err
    assert store.load_view(root, "laptop").teach.area("work_area", CAMERA) is None


def test_a_saved_snapshot_from_before_a_move_is_refused(root):
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    snap = snapshot_only(root)
    taken = epoch_now(root)
    moved = camera_pose.bump(root / "runs", "laptop", CAMERA, "test: the car moved")
    code, out, err = run(root, ["area", CAMERA, "work_area", "--snapshot", str(snap), "--polygon", POLYGON],
                         FakeCar(image=b"not used"))
    assert code == 1 and f"taken in camera pose epoch {taken}" in err and moved in err, err
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_a_saved_snapshot_with_no_epoch_record_is_refused(root):
    snap = root / "elsewhere.png"
    snap.write_bytes(png())
    code, out, err = run(root, ["area", CAMERA, "work_area", "--snapshot", str(snap), "--polygon", POLYGON],
                         FakeCar(image=b"not used"))
    assert code == 1 and "no camera pose epoch record" in err, err


def test_an_area_records_the_epoch_its_snapshot_was_taken_in(root):
    assert epoch_now(root) is None  # a first camera teach starts the epoch
    snap = snapshot_only(root)
    taken = epoch_now(root)
    assert camera_pose.is_token(taken)
    code, out, err = run(root, ["area", CAMERA, "work_area", "--snapshot", str(snap), "--polygon", POLYGON],
                         FakeCar(image=b"not used"))
    assert code == 0, err
    assert store.load_view(root, "laptop").teach.area("work_area", CAMERA).camera_epoch == taken == epoch_now(root)


def test_a_teach_in_a_known_epoch_keeps_it(root):
    held = camera_pose.restore(root / "runs", "laptop", CAMERA, "20261202T080000Z-0a0b0c", "test: camera-home")
    code, out, err = run(root, ["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT)], floor_car())
    assert code == 0, err
    assert store.load_view(root, "laptop").teach.floor(CAMERA).camera_epoch == held == epoch_now(root)
    code, out, err = run(root, ["area", CAMERA, "work_area", "--polygon", POLYGON], FakeCar(image=png()))
    assert code == 0, err
    assert store.load_view(root, "laptop").teach.area("work_area", CAMERA).camera_epoch == held


def test_a_floor_from_a_saved_snapshot_records_its_epoch(root):
    snap = snapshot_only(root, "floor")
    taken = epoch_now(root)
    code, out, err = run(root, ["floor", CAMERA, "--snapshot", str(snap), "--marks", typed(LEFT_TO_RIGHT)],
                         FakeCar(image=b"not used"))
    assert code == 0, err
    assert store.load_view(root, "laptop").teach.floor(CAMERA).camera_epoch == taken


# ------------------------------------------------------------------ place (A6)


def pose_msg(k, x=1.25, y=-0.5, yaw=math.pi / 2, frame="map"):
    return {"header": {"stamp": {"sec": 2000 + k, "nanosec": 0}, "frame_id": frame},
            "pose": {"position": {"x": x, "y": y, "z": 0.0},
                     "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}


def state_msg(ok=True, epoch=3, age_s=0.1):
    return {"data": json.dumps({"ok": ok, "epoch": epoch, "age_s": age_s})}


class PlaceCar(FakeCar):
    """Serves /hive/localization_state and /hive/robot_pose (the last message stays the latest); save_map writes,
    like map_saver_cli, <name>.pgm and <name>.yaml: 10 m x 10 m at 0.05 m, origin (-5, -5), free in the middle."""

    def __init__(self, states=None, poses=None, save_result=0, write_map=True):
        super().__init__()
        self.states = list(states or [state_msg()] * 2)
        self.poses = list(poses or [pose_msg(k) for k in range(5)])
        self.save_result, self.write_map = save_result, write_map
        self.missions = []

    async def read(self, topic, mtype, timeout_ms):
        self.reads.append((topic, mtype, timeout_ms))
        queue = {"/hive/localization_state": self.states, "/hive/robot_pose": self.poses}[topic]
        return SimpleNamespace(message=queue.pop(0) if len(queue) > 1 else queue[0], truncated=False)

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        self.missions.append((steps, name, timeout_s, mission_id))
        base = steps[0]["inputs"]["request"]["name"]["data"]
        if self.write_map:
            grid = np.full((200, 200), 205, dtype=np.uint8)
            grid[60:140, 60:140] = 254
            cv2.imwrite(base + ".pgm", grid)
            Path(base + ".yaml").write_text(
                f"image: {Path(base).name}.pgm\nmode: trinary\nresolution: 0.05\norigin: [-5.0, -5.0, 0]\n"
                "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n", encoding="utf-8")
        step = {"id": steps[0]["id"], "status": "ok", "outputs": {"success": True, "result": self.save_result}}
        return mission_id, MissionResult("ok", "done", (step,), {})


@pytest.mark.parametrize("make_car, expect", [
    (lambda: PlaceCar(states=[state_msg(ok=False)]), "localization is not ok"),
    (lambda: PlaceCar(states=[{"data": "{}"}]), "localization_state"),
    (lambda: PlaceCar(states=[state_msg(epoch=3), state_msg(epoch=4)]), "epoch changed from 3 to 4"),
    (lambda: PlaceCar(poses=[pose_msg(k, frame="odom") for k in range(3)]), "frame odom"),
    (lambda: PlaceCar(poses=[pose_msg(0)]), "stale"),
    (lambda: PlaceCar(save_result=1), "save_map"),
    (lambda: PlaceCar(write_map=False), "no map file"),
    (lambda: PlaceCar(poses=[pose_msg(k, x=20.0) for k in range(3)]), "outside the saved map"),
])
def test_a_place_is_refused(root, make_car, expect):
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    code, out, err = run(root, ["place", LIDAR, "dropoff_zone", "--timeout-ms", "200"], make_car())
    assert code == 1 and expect in err, err
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_a_bad_pose_frame_is_refused_before_the_map_is_saved(root):
    car = PlaceCar(poses=[pose_msg(k, frame="odom") for k in range(3)])
    code, _, err = run(root, ["place", LIDAR, "dropoff_zone"], car)
    assert code == 1 and car.missions == [], err


def test_a_place_is_taught_with_the_map_it_was_taught_on(root):
    car = PlaceCar()
    code, out, err = run(root, ["place", LIDAR, "dropoff_zone"], car)
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.place("dropoff_zone", LIDAR)
    assert (entry.profile, entry.evidence, entry.frame_id, entry.epoch) == ("laptop", "emulated", "map", 3)
    assert (entry.sensor, entry.topic) == ("robot_pose", "/hive/robot_pose")
    assert (entry.pose.x, entry.pose.y) == pytest.approx((1.25, -0.5)) and entry.pose.yaw == pytest.approx(math.pi / 2)
    (steps, _name, _timeout, mission_id), = car.missions
    assert [s["capability"] for s in steps] == ["save_map"] and mission_id
    base = steps[0]["inputs"]["request"]["name"]["data"]
    pgm = root / entry.map.path
    assert Path(base).is_absolute() and Path(base + ".pgm").resolve() == pgm.resolve()
    assert entry.map.path.startswith("runs/teach/laptop/lidar_01/") and entry.map.id == Path(base).name
    assert entry.map.sha256 == hashlib.sha256(pgm.read_bytes()).hexdigest()
    assert len(list(pgm.parent.glob("dropoff_zone_*.place.png"))) == 1
    assert "map cell at the pose: free" in out and "wrote teach.places.dropoff_zone.lidar_01" in out
    assert entry.note is None  # a SLAM place
    # the state before and after the map save, and a pose newer than the first one read
    assert [r[0] for r in car.reads] == ["/hive/localization_state", "/hive/robot_pose", "/hive/robot_pose",
                                         "/hive/localization_state"]


def test_knowledge_cli_hands_teach_over(root, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "main", lambda argv, environ=None: seen.setdefault("argv", argv) and 0)
    assert kcli.main(["--root", str(root), "teach", "area", CAMERA, "work_area"], environ={}) == 0
    assert seen["argv"] == ["--root", str(root), "area", CAMERA, "work_area"]


# ------------------------------------------------------------------ place on a tracked body (A10)

STAMP, LEASE = "20261128T120000Z", 7
OBSERVER_AT = (0.55, 1.5)  # lidar_01 parked; gripper_01 started at (0.55, 0.55)


def _box(data, cx, cy, half):
    for my in range(data.shape[0]):
        for mx in range(data.shape[1]):
            if abs((mx + 0.5) * 0.05 - cx) <= half and abs((my + 0.5) * 0.05 - cy) <= half:
                data[my, mx] = 100


def _write_map(run, stem, data):
    img = np.full(data.shape, 205, dtype=np.uint8)
    img[data == 0], img[data == 100] = 254, 0
    cv2.imwrite(str(run / f"{stem}.pgm"), np.flipud(img))  # top row = highest y, like the localizer's pgm
    (run / f"{stem}.yaml").write_text(json.dumps(
        {"image": f"{stem}.pgm", "mode": "trinary", "resolution": 0.05, "origin": [0.0, 0.0, 0.0], "negate": 0,
         "occupied_thresh": 0.65, "free_thresh": 0.25}) + "\n", encoding="utf-8")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tracked_run(root, blocker=None, pgid=None, observer=LIDAR, tamper=False, env=True):
    """What track_up.sh leaves for a running localizer: runs/track/<stamp>/<tracked>/ with the observer's map as
    received (the tracked car's start footprint on it), the tracked static map (that footprint cleared, the parked
    observer stamped in), start.json, and runs/track/<tracked>.env. A 4 m x 3 m arena with walls at 0.05 m."""
    run = root / "runs" / "track" / STAMP / GRIPPER
    run.mkdir(parents=True)
    walls = np.zeros((60, 80), dtype=np.int16)
    walls[[0, -1], :] = 100
    walls[:, [0, -1]] = 100
    seen, nav = walls.copy(), walls.copy()
    _box(seen, 0.55, 0.55, 0.15)
    _box(nav, *OBSERVER_AT, 0.15)
    if blocker:
        _box(seen, *blocker, 0.05)
        _box(nav, *blocker, 0.05)
    _write_map(run, "map", nav)
    _write_map(run, "observer_map", seen)
    files = {n: _sha(run / n) for n in ("map.pgm", "map.yaml", "observer_map.pgm", "observer_map.yaml")}
    start = {"schema": "hive.track-start.v1", "tracked": GRIPPER, "observer": LIDAR, "at": "dropoff_zone",
             "initial": {"x": 0.55, "y": 0.55, "yaw": 0.0, "evidence": "operator"}, "lease_epoch": LEASE,
             "since": 1764331200.0, "observer_pose": {"x": OBSERVER_AT[0], "y": OBSERVER_AT[1], "yaw": 0.0},
             "params_sha256": "0" * 64, "files": files}
    (run / "start.json").write_text(json.dumps(start, indent=2) + "\n", encoding="utf-8")
    if tamper:
        (run / "map.yaml").write_text((run / "map.yaml").read_text(encoding="utf-8") + "\n", encoding="utf-8")
    if env:
        (root / "runs" / "track" / f"{GRIPPER}.env").write_text(
            f"TRACK_PGID={os.getpgrp() if pgid is None else pgid}\nTRACK_ROBOT={GRIPPER}\n"
            f"TRACK_OBSERVER={observer}\nTRACK_DIR={run}\n", encoding="utf-8")
    return run


def _dead_pgid():
    proc = subprocess.Popen(["true"], start_new_session=True)
    proc.wait()
    return proc.pid


def track_msg(ok=True, epoch=LEASE, tracked=GRIPPER):
    reason = None if ok else "unconfirmed"
    return {"data": json.dumps({"schema": "hive.track-state.v1", "tracked": tracked, "observer": LIDAR, "ok": ok,
                                "reason": reason, "epoch": epoch, "confirmed": ok, "strip_free": True,
                                "strip_m": 0.16, "lost": False, "ambiguous": False, "updates": 40, "age_s": 0.05,
                                "sigma_xy_m": 0.01, "candidates": 1, "confirm": None})}


def tracked_pose(k, x=0.6, y=0.62, yaw=-1.5):
    return pose_msg(k, x=x, y=y, yaw=yaw)


class TrackedPlaceCar(PlaceCar):
    """A tracked body: /hive/localization_state and /hive/robot_pose from the peer localizer, /hive/track_state;
    it has no save_map (a mission is a test failure)."""

    def __init__(self, tracks=None, states=None, poses=None):
        super().__init__(states=states or [state_msg(epoch=LEASE)] * 2,
                         poses=poses or [tracked_pose(k) for k in range(5)])
        self.tracks = list(tracks or [track_msg()])

    async def read(self, topic, mtype, timeout_ms):
        if topic != "/hive/track_state":
            return await super().read(topic, mtype, timeout_ms)
        self.reads.append((topic, mtype, timeout_ms))
        return SimpleNamespace(message=self.tracks.pop(0) if len(self.tracks) > 1 else self.tracks[0],
                               truncated=False)

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        raise AssertionError(f"a tracked place saves no map: {steps}")


@pytest.mark.parametrize("make_run, make_car, expect", [
    (lambda r: tracked_run(r, env=False), TrackedPlaceCar, "scripts/track_up.sh gripper_01 --observer lidar_01"),
    (lambda r: tracked_run(r, pgid=_dead_pgid()), TrackedPlaceCar, "not running"),
    (lambda r: tracked_run(r, observer=CAMERA), TrackedPlaceCar, "observer camera_01"),
    (lambda r: tracked_run(r, tamper=True), TrackedPlaceCar, "changed since the localizer started"),
    (tracked_run, lambda: TrackedPlaceCar(states=[state_msg(ok=False, epoch=LEASE)]), "localization is not ok"),
    (tracked_run, lambda: TrackedPlaceCar(tracks=[track_msg(ok=False)]), "the track is not ok (unconfirmed)"),
    (tracked_run, lambda: TrackedPlaceCar(tracks=[track_msg(tracked=CAMERA)]), "of camera_01, not gripper_01"),
    (tracked_run, lambda: TrackedPlaceCar(tracks=[{"data": "{}"}]), "track_state"),
    (tracked_run, lambda: TrackedPlaceCar(states=[state_msg(epoch=LEASE), state_msg(epoch=LEASE + 1)]),
     "epoch changed from 7 to 8"),
    (tracked_run, lambda: TrackedPlaceCar(tracks=[track_msg(epoch=LEASE + 1)]), "epoch changed from 7 to 8"),
    (tracked_run, lambda: TrackedPlaceCar(states=[state_msg(epoch=LEASE + 1)] * 2,
                                          tracks=[track_msg(epoch=LEASE + 1)]), "started in observer epoch 7"),
    (tracked_run, lambda: TrackedPlaceCar(poses=[tracked_pose(0)]), "stale"),
    (tracked_run, lambda: TrackedPlaceCar(poses=[tracked_pose(k, x=20.0) for k in range(3)]),
     "outside the saved map"),
    (lambda r: tracked_run(r, blocker=(0.575, 1.05)), TrackedPlaceCar, "lidar_01 at (0.55, 1.50) cannot see"),
])
def test_a_tracked_place_is_refused(root, make_run, make_car, expect):
    make_run(root)
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    code, out, err = run(root, ["place", GRIPPER, "dropoff_zone", "--timeout-ms", "200"], make_car())
    assert code == 1 and expect in err, err
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_a_tracked_place_is_taught_on_the_localizer_map_in_the_observer_epoch(root):
    # the sight line from the observer crosses its own stamp on the tracked map and the gripper's start footprint
    # on the observer's map: neither is an obstacle on both, so the place is seen
    run_dir = tracked_run(root)
    car = TrackedPlaceCar()
    code, out, err = run(root, ["place", GRIPPER, "dropoff_zone"], car)
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.place("dropoff_zone", GRIPPER)
    assert (entry.profile, entry.evidence, entry.note, entry.epoch) == ("laptop", "emulated", "tracked", LEASE)
    assert (entry.sensor, entry.topic, entry.frame_id) == ("robot_pose", "/hive/robot_pose", "map")
    assert (entry.pose.x, entry.pose.y, entry.pose.yaw) == pytest.approx((0.6, 0.62, -1.5))
    assert entry.map.path == f"runs/track/{STAMP}/{GRIPPER}/map.pgm" and entry.map.id == f"{STAMP}_{GRIPPER}_map"
    assert entry.map.sha256 == _sha(run_dir / "map.pgm")
    assert car.missions == []
    assert [r[0] for r in car.reads] == ["/hive/localization_state", "/hive/robot_pose", "/hive/robot_pose",
                                         "/hive/track_state", "/hive/localization_state"]
    assert len(list((root / "runs" / "teach" / "laptop" / GRIPPER).glob("dropoff_zone_*.place.png"))) == 1
    assert "lidar_01 at (0.55, 1.50) sees the place" in out and "map cell at the pose: free" in out
    assert "it holds while observer epoch 7 lasts" in out


# ------------------------------------------------------------------ floor (A11)

YELLOW_BGR = (40, 205, 235)   # the arena's colors.yellow [235, 205, 40], BGR
LEFT_TO_RIGHT = sorted(FLOOR_XY, key=lambda p: floor_project(*p)[0])   # the order blob mode pairs them in
MARK_PX = [floor_project(x, y) for x, y in LEFT_TO_RIGHT]


def marks_png(pixels, w=640, h=480, half=4):
    """Grey, with a 9x9 yellow square per (u, v): centred on u, its lowest row at v (its floor contact pixel)."""
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for u, v in pixels:
        u, v = int(round(u)), int(round(v))
        img[v - 2 * half:v + 1, u - half:u + half + 1] = YELLOW_BGR
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def typed(points):
    return " ".join(f"{x:g},{y:g}" for x, y in points)


def floor_car(pixels=None):
    return FakeCar(image=marks_png(MARK_PX if pixels is None else pixels))


def _one_wrong(points, k=2, dy=0.3):
    points = list(points)
    points[k] = (points[k][0], points[k][1] + dy)
    return points


@pytest.mark.parametrize("argv, car, expect", [
    (["floor", GRIPPER], floor_car(), "no camera sensor"),
    (["floor", CAMERA], floor_car(), "give --marks"),
    (["floor", CAMERA, "--marks", "1,2 3,x"], floor_car(), "--marks"),
    (["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT)], FakeCar(image=png()), "no marks"),
    (["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT[:-1])], floor_car(), "7 marks found in the image, 6 typed"),
    (["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT[:4])], floor_car(MARK_PX[:4]), "min_marks is 5"),
    (["floor", CAMERA, "--marks", typed(_one_wrong(LEFT_TO_RIGHT))], floor_car(),
     "above perception.floor.max_reprojection_px"),
    (["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT)],
     floor_car(MARK_PX + [(MARK_PX[0][0] + 2, MARK_PX[0][1] - 20)]), "order is not certain"),
    (["floor", CAMERA, "--clicked", typed(MARK_PX[:6]), "--marks", typed(LEFT_TO_RIGHT)], floor_car(),
     "6 --clicked pixels, 7 --marks"),
])
def test_floor_refused(root, argv, car, expect):
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    code, out, err = run(root, argv, car)
    assert code == 1, out
    assert expect in err, err
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_floor_refused_without_a_floor_policy(root):
    path = root / "arena" / "arena.laptop.yaml"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = [line for line in lines if not line.startswith("  floor:")]
    assert len(kept) == len(lines) - 1   # the laptop arena holds perception.floor on one line
    path.write_text("".join(kept), encoding="utf-8")
    code, _, err = run(root, ["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT)], floor_car())
    assert code == 1 and "no perception.floor" in err, err


def test_a_floor_is_taught_from_its_marks_and_the_operator_is_told_to_remove_them(root):
    code, out, err = run(root, ["floor", CAMERA, "--marks", typed(LEFT_TO_RIGHT)], floor_car())
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.floor(CAMERA)
    assert (entry.profile, entry.evidence, entry.mode, entry.sensor) == ("laptop", "emulated", "blobs", "camera")
    assert entry.rms_px < 1.0 and len(entry.marks) == len(FLOOR_XY)
    assert [m.xy_m for m in entry.marks] == [pytest.approx(p) for p in LEFT_TO_RIGHT]
    for (x, y), px in zip(LEFT_TO_RIGHT, MARK_PX):
        assert floor.to_floor(entry.h_px_to_m, px) == pytest.approx((x, y), abs=0.03)
    teach_dir = root / "runs" / "teach" / "laptop" / CAMERA
    assert entry.image.path.startswith(f"runs/teach/laptop/{CAMERA}/floor_") and entry.image.width == 640
    assert entry.image.sha256 == hashlib.sha256((root / entry.image.path).read_bytes()).hexdigest()
    assert len(list(teach_dir.glob("floor_*.marks.png"))) == 1
    assert f"wrote teach.floors.{CAMERA}" in out and "RMS" in out
    assert "remove the 7 marks from the arena before any trial" in out


def test_floor_snapshot_only_numbers_the_marks_then_teaches_from_the_saved_snapshot(root):
    code, out, err = run(root, ["floor", CAMERA, "--snapshot-only"], floor_car())
    assert code == 0, err
    assert "7 marks, left to right" in out and "--marks" in out
    teach_dir = root / "runs" / "teach" / "laptop" / CAMERA
    snap = [p for p in teach_dir.glob("floor_*.png") if p.name.count(".") == 1]
    assert len(snap) == 1 and store.load_view(root, "laptop").teach.floor(CAMERA) is None
    code, out, err = run(root, ["floor", CAMERA, "--snapshot", str(snap[0]), "--marks", typed(LEFT_TO_RIGHT)],
                         FakeCar(image=b"not used"))
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.floor(CAMERA)
    assert entry.image.sha256 == hashlib.sha256(snap[0].read_bytes()).hexdigest()


def test_a_clicked_floor_pairs_the_pixels_in_the_order_given(root):
    clicked = " ".join(f"{u:.3f},{v:.3f}" for u, v in reversed(MARK_PX))
    code, out, err = run(root, ["floor", CAMERA, "--clicked", clicked, "--marks", typed(reversed(LEFT_TO_RIGHT))],
                         FakeCar(image=png(640, 480)))
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.floor(CAMERA)
    assert entry.mode == "clicked" and entry.rms_px < 0.05
    assert entry.marks[0].xy_m == pytest.approx(LEFT_TO_RIGHT[-1])


# ------------------------------------------------------------------ approach stop (A13)

RED_BGR, BLUE_BGR = (35, 30, 215), (200, 40, 30)


def blocks_png(*blocks, w=320, h=240):
    """Grey 320x240 with 12x12 blocks: (x, y, bgr) is the block's top-left corner."""
    img = np.full((h, w, 3), 120, dtype=np.uint8)
    for x, y, bgr in blocks:
        img[y:y + 12, x:x + 12] = bgr
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


CENTRED = (154, 100, RED_BGR)   # columns 154-165: centroid 159.5, the centre of 320; bottom row 111


@pytest.mark.parametrize("argv, image, expect", [
    (["approach", GRIPPER, "--standoff-m", "0.3"], blocks_png(CENTRED), "no camera sensor"),
    (["approach", CAMERA, "--standoff-m", "0"], blocks_png(CENTRED), "positive number"),
    (["approach", CAMERA, "--standoff-m", "nan"], blocks_png(CENTRED), "positive number"),
    (["approach", CAMERA, "--standoff-m", "0.3"], blocks_png(), "no blob of a profiled label"),
    (["approach", CAMERA, "--standoff-m", "0.3"], blocks_png(CENTRED, (40, 100, BLUE_BGR)), "2 blobs"),
    (["approach", CAMERA, "--standoff-m", "0.3"], blocks_png(CENTRED, (260, 100, RED_BGR)), "2 blobs"),
    (["approach", CAMERA, "--standoff-m", "0.3"], blocks_png((200, 100, RED_BGR)), "off centre"),
    # bottom row 235: 4 rows above the last, under stop_tol_past_px 8 + 1
    (["approach", CAMERA, "--standoff-m", "0.3"], blocks_png((154, 224, RED_BGR)), "could not be verified"),
])
def test_bad_an_approach_stop_is_refused(root, argv, image, expect):
    before = (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8")
    code, out, err = run(root, argv, FakeCar(image=image))
    assert code == 1, out
    assert expect in err, err
    assert (root / "arena" / "arena.laptop.yaml").read_text(encoding="utf-8") == before


def test_bad_an_approach_stop_needs_its_standoff(root):
    code, _, _ = run(root, ["approach", CAMERA], FakeCar(image=blocks_png(CENTRED)))
    assert code == 2


def test_bad_an_approach_stop_without_the_approach_policy_is_refused(root):
    path = root / "arena" / "arena.laptop.yaml"
    text = path.read_text(encoding="utf-8")
    start = text.index("  approach_object:")
    end = text.index("  camera_home:", start)
    path.write_text(text[:start] + text[end:], encoding="utf-8")
    code, _, err = run(root, ["approach", CAMERA, "--standoff-m", "0.3"], FakeCar(image=blocks_png(CENTRED)))
    assert code == 1 and "no perception.approach_object" in err, err


def test_an_approach_stop_is_its_blobs_bottom_row_with_no_camera_epoch(root):
    car = FakeCar(image=blocks_png((154, 100, BLUE_BGR)))
    code, out, err = run(root, ["approach", CAMERA, "--standoff-m", "0.3"], car)
    assert code == 0, err
    entry = store.load_view(root, "laptop").teach.approach(CAMERA)
    assert (entry.label, entry.stop_row, entry.standoff_m, entry.center_err_px) == ("blue_block", 111, 0.3, 0.0)
    assert entry.evidence == "emulated" and entry.sensor == "camera" and entry.topic
    assert entry.image.width == 320 and entry.image.height == 240
    assert entry.image.sha256 == hashlib.sha256((root / entry.image.path).read_bytes()).hexdigest()
    assert "camera_epoch" not in entry.model_dump()
    assert epoch_now(root) is None   # a mount property: it neither needs nor starts a camera pose epoch
    assert "stop row 111" in out and "remove the object" in out
