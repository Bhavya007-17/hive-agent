"""Tests for scripts/perception_params.py: the B2 perception node parameters of one camera robot.

Falsification first: every refusal (a robot without a camera + depth, a needed fact unknown, the emulated detector
off the laptop, a desktop with no chosen detector, an unknown backend, a backend without weights, a bad driver file)
is shown on a temp root (copies of the real robots/, arena/ and fleet files) with one deliberate break, before the
real camera_01 is built on both profiles."""
import shutil
from pathlib import Path

import pytest
import yaml

import perception_params as pp

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path):
    r = tmp_path / "root"
    r.mkdir()
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, r / name)
    for name in ("robots", "arena"):
        shutil.copytree(REPO / name, r / name)
    return r


def edit_yaml(path, change):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------- refusals


def test_a_robot_without_a_camera_and_depth_is_refused(root):
    with pytest.raises(pp.PerceptionParamsError, match="needs a camera and a depth sensor"):
        pp.build(root, "lidar_01", "laptop")


def test_a_needed_fact_unknown_on_the_profile_is_refused(root):
    edit_yaml(root / "robots" / "camera_01.measured.yaml", lambda d: d["facts"].pop("depth.registered_topic"))
    with pytest.raises(pp.PerceptionParamsError, match="unknown on profile desktop: depth.registered_topic"):
        pp.build(root, "camera_01", "desktop", "yolo_world", "w.pt")


def test_the_emulated_detector_is_refused_off_the_laptop(root):
    with pytest.raises(pp.PerceptionParamsError, match="only on the laptop"):
        pp.build(root, "camera_01", "desktop", "emulated_color")


def test_a_desktop_without_a_chosen_detector_is_refused(root, monkeypatch):
    monkeypatch.setattr(pp, "DESKTOP_BACKEND", None)   # as before B2's bench chose one
    with pytest.raises(pp.PerceptionParamsError, match="no detector chosen for the desktop"):
        pp.build(root, "camera_01", "desktop")


@pytest.mark.parametrize("backend, weights, expect", [("sam", "w.pt", "unknown detector backend"),
                                                      ("yoloe", None, "needs --weights")])
def test_a_bad_backend_is_refused(root, backend, weights, expect):
    with pytest.raises(pp.PerceptionParamsError, match=expect):
        pp.build(root, "camera_01", "desktop", backend, weights)


@pytest.mark.parametrize("change, expect", [
    (lambda d: d.update(schema="hive.driver-params.v0"), "schema must be"),
    (lambda d: d.update(robot_id="lidar_01"), "robot_id must be camera_01"),
    (lambda d: d.update(node="camera/camera"), "absolute node name"),
    (lambda d: d.update(steps=[["align_depth.enable"]]), "steps must be"),
    (lambda d: d.update(evidence=" "), "evidence must"),
    (lambda d: d.update(settle_s=0), "settle_s must be"),
    (lambda d: d.update(settle_s=True), "settle_s must be"),
    (lambda d: d.pop("settle_s"), r"unknown or missing keys \['settle_s'\]"),
    (lambda d: d.update(extra=1), "unknown or missing keys"),
])
def test_a_bad_driver_file_is_refused(root, change, expect):
    edit_yaml(pp.driver_file(root, "camera_01"), change)
    with pytest.raises(pp.PerceptionParamsError, match=expect):
        pp.build(root, "camera_01", "desktop", "yolo_world", "w.pt")


def test_main_refuses_with_exit_1_and_writes_nothing(root, tmp_path, capsys):
    out = tmp_path / "out"
    assert pp.main(["--root", str(root), "build", "lidar_01", "--out", str(out)], {"HIVE_FLEET": "laptop"}) == 1
    assert "REFUSED" in capsys.readouterr().err and not out.exists()


# ---------------------------------------------------------------- approvals


def test_laptop_camera_01_is_the_emulated_depth_with_the_emulated_detector(root, tmp_path):
    out = tmp_path / "out"
    assert pp.main(["--root", str(root), "build", "camera_01", "--out", str(out)], {"HIVE_FLEET": "laptop"}) == 0
    doc = yaml.safe_load((out / "perception-params.json").read_text())
    assert doc["schema"] == pp.SCHEMA and doc["profile"] == "laptop"
    assert doc["backend"] == {"name": "emulated_color", "emulated": True, "weights": None, "min_area_px": 30,
                              "s_min": 150, "policy": ["perception.detect.emulated_min_area_px",
                                                       "perception.detect.emulated_s_min"]}
    assert doc["topics"]["depth"] == doc["facts"]["depth.registered_topic"]["value"]
    assert doc["facts"]["depth.registered_topic"]["evidence"] == "emulated"
    assert doc["driver"] is None                      # the driver file is the desktop's
    assert doc["tracker"]["kind"] == "csrt" and doc["image"]["depth_encoding"] == "16UC1"


def test_desktop_camera_01_reads_the_aligned_depth_and_sets_the_driver(root):
    doc = pp.build(root, "camera_01", "desktop", "yolo_world", "yolov8s-worldv2.pt")
    assert doc["topics"]["depth"] == "/camera/camera/aligned_depth_to_color/image_raw"
    assert doc["topics"]["info"] == "/camera/camera/aligned_depth_to_color/camera_info"
    assert doc["facts"]["depth.registered_topic"]["evidence"] == "observed"
    assert doc["backend"]["emulated"] is False and doc["backend"]["policy"] == ["perception.detect.yolo_world_min_score"]
    assert doc["driver"]["node"] == "/camera/camera" and ["align_depth.enable", True] in doc["driver"]["steps"]
    assert doc["driver"]["steps"][-3:] == [["rgb_camera.enable_auto_exposure", False], ["rgb_camera.exposure", 60],
                                           ["rgb_camera.gain", 128]]   # B3: the short colour exposure
    assert doc["driver"]["settle_s"] == 8.0
    bare = pp.build(root, "camera_01", "desktop", with_detector=False)   # capture + bench tools
    assert bare["backend"] is None and bare["driver"] == doc["driver"]


def test_desktop_without_a_backend_runs_the_detector_the_bench_chose(root):
    doc = pp.build(root, "camera_01", "desktop")
    assert (doc["backend"]["name"], doc["backend"]["weights"]) == ("yolo_world", "yolov8s-worldv2.pt")
    assert doc["backend"]["emulated"] is False


# ---------------------------------------------------------------- the scene describer (vision model)


@pytest.mark.parametrize("vlm", ["", "two words", 7])
def test_a_bad_vision_model_id_is_refused(root, vlm):
    with pytest.raises(pp.PerceptionParamsError, match="--vlm must be an Ollama model id"):
        pp.build(root, "camera_01", "desktop", vlm=vlm)


def test_a_vision_model_without_its_policy_bounds_is_refused(root, tmp_path, capsys):
    policy = root / "arena" / "policy.yaml"
    policy.write_text(policy.read_text(encoding="utf-8").replace("      timeout_s: {value: 6,", "      timeout_x: {value: 6,"),
                      encoding="utf-8")
    with pytest.raises(pp.PerceptionParamsError, match="perception.describe.timeout_s"):
        pp.build(root, "camera_01", "desktop")
    assert pp.main(["--root", str(root), "check", "camera_01"], {"HIVE_FLEET": "desktop"}) == 1
    assert "REFUSED" in capsys.readouterr().err
    assert pp.build(root, "camera_01", "desktop", vlm="none")["vlm"] is None   # off: no bounds needed


def test_desktop_describes_with_the_chosen_local_model_and_the_policy_bounds(root):
    doc = pp.build(root, "camera_01", "desktop")
    v = doc["vlm"]
    assert (v["backend"], v["model"], v["url"]) == ("ollama", pp.DESKTOP_VLM["model"], "http://127.0.0.1:11434")
    assert (v["timeout_s"], v["warm_timeout_s"], v["max_tokens"], v["num_ctx"], v["keep_alive_s"]) == (6, 60, 160, 2048,
                                                                                                    -1)
    assert v["policy"] == list(pp.VLM_POLICY.values()) and set(v["policy"]) <= set(doc["policy"])
    assert doc["services"]["describe"] == "/hive/perception/describe"
    assert v["timeout_s"] < 10.0          # under the agent's service call bound (act/agenticros.py Timeouts.service)


def test_the_laptop_has_no_vision_model_unless_asked_and_none_turns_it_off(root):
    assert pp.build(root, "camera_01", "laptop")["vlm"] is None
    asked = pp.build(root, "camera_01", "laptop", vlm="moondream")
    assert asked["vlm"]["model"] == "moondream"
    assert pp.build(root, "camera_01", "desktop", vlm="none")["vlm"] is None
    assert pp.build(root, "camera_01", "laptop")["services"]["describe"] == "/hive/perception/describe"
