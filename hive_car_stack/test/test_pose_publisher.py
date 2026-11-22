"""Tests of hive_car_stack.pose_publisher: the pure rules (state document, ok, epoch file) first, then the node in
ROS domain 73 against a TF tree a test node publishes (a test double of the nav stack, not a car).

Falsification first: a stale or missing transform, a pose from before a SLAM reset and a corrupt epoch file are
each shown refused before the healthy case is accepted."""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hive_car_stack import pose_publisher as pp

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- pure rules


def test_state_document_has_exactly_ok_epoch_age():
    assert json.loads(pp.state_text(True, 3, 0.1234)) == {"ok": True, "epoch": 3, "age_s": 0.123}
    assert json.loads(pp.state_text(False, 3, None)) == {"ok": False, "epoch": 3, "age_s": None}


@pytest.mark.parametrize("age, after_reset, ok", [
    (None, True, False),        # no transform at all
    (0.80, True, False),        # older than max_age_s
    (-0.5, True, False),        # from the future beyond the clock slack: never trusted
    (0.20, False, False),       # older than the last SLAM reset: the old map's pose
    (0.20, True, True),
    (0.69, True, True),
])
def test_ok_needs_a_fresh_pose_of_this_epoch(age, after_reset, ok):
    assert pp.judge(age, after_reset, max_age_s=0.69) is ok


def test_epoch_starts_at_1_and_increments(tmp_path):
    path = tmp_path / "nav" / "epoch"
    assert pp.next_epoch(path) == 1
    assert pp.next_epoch(path) == 2
    assert path.read_text(encoding="utf-8") == "2\n"


@pytest.mark.parametrize("text", ["", "x\n", "-1\n", "1.5\n", "true\n"])
def test_a_corrupt_epoch_file_is_refused(tmp_path, text):
    path = tmp_path / "epoch"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(pp.EpochError) as info:
        pp.next_epoch(path)
    print("REJECTED: " + str(info.value))
    assert path.read_text(encoding="utf-8") == text  # untouched


def test_yaw_of_a_quaternion():
    assert math.isclose(pp.yaw_of(0.0, 0.0, math.sin(0.4), math.cos(0.4)), 0.8)


# ---------------------------------------------------------------- the node

rclpy = pytest.importorskip("rclpy", reason="rclpy is not importable: source scripts/ros_local_env.sh first")
DOMAIN = 73


def _node_proc(tmp_path, epoch_file, max_age_s=0.6):
    params = tmp_path / "pose.yaml"
    params.write_text(json.dumps({"hive_pose_publisher": {"ros__parameters": {
        "robot_id": "test_car", "map_frame": "map", "base_frame": "base_footprint", "rate_hz": 5.0,
        "max_age_s": max_age_s, "pose_topic": "/hive/robot_pose", "state_topic": "/hive/localization_state",
        "epoch_file": str(epoch_file), "reset_service": "/test_slam/reset"}}}), encoding="utf-8")
    env = {**os.environ, "ROS_DOMAIN_ID": str(DOMAIN), "PYTHONPATH": str(REPO / "hive_car_stack") + os.pathsep
           + os.environ.get("PYTHONPATH", "")}
    return subprocess.Popen([sys.executable, "-m", "hive_car_stack.pose_publisher", "--ros-args", "--params-file",
                             str(params)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=True)


class _Probe:
    def __init__(self):
        from geometry_msgs.msg import PoseStamped, TransformStamped
        from rclpy.executors import SingleThreadedExecutor
        from std_msgs.msg import String
        from tf2_ros import TransformBroadcaster
        self.context = rclpy.Context()
        rclpy.init(context=self.context, domain_id=DOMAIN, args=[])
        self.node = rclpy.create_node("pose_probe", context=self.context)
        self.TransformStamped = TransformStamped
        self.tf = TransformBroadcaster(self.node)
        self.states, self.poses = [], []
        self.node.create_subscription(String, "/hive/localization_state",
                                      lambda m: self.states.append(json.loads(m.data)), 10)
        self.node.create_subscription(PoseStamped, "/hive/robot_pose", lambda m: self.poses.append(m), 10)
        self.ex = SingleThreadedExecutor(context=self.context)
        self.ex.add_node(self.node)

    def send_tf(self, x, y, yaw, age_s=0.0, at=None):
        t = self.TransformStamped()
        t.header.stamp = at.to_msg() if at is not None else \
            (self.node.get_clock().now() - rclpy.duration.Duration(seconds=age_s)).to_msg()
        t.header.frame_id, t.child_frame_id = "map", "base_footprint"
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z, t.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.tf.sendTransform(t)

    def run(self, seconds, tf=None):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if tf is not None:
                self.send_tf(*tf)
            self.ex.spin_once(timeout_sec=0.05)

    def close(self):
        self.node.destroy_node()
        self.context.try_shutdown()


def _stop(proc):
    import signal
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(5)


def test_node_reports_not_ok_without_tf_then_ok_with_a_fresh_pose(tmp_path):
    epoch_file = tmp_path / "epoch"
    epoch_file.write_text("6\n", encoding="utf-8")
    proc = _node_proc(tmp_path, epoch_file)
    probe = _Probe()
    try:
        probe.run(3.0)
        assert probe.states, "no /hive/localization_state without TF"
        assert all(s == {"ok": False, "epoch": 7, "age_s": None} for s in probe.states)
        assert not probe.poses  # no pose is published without a transform
        probe.states.clear()
        probe.run(2.0, tf=(1.0, 2.0, 0.5, 2.0))  # a transform 2 s old: stale
        assert probe.states and not any(s["ok"] for s in probe.states)
        probe.states.clear()
        probe.run(3.0, tf=(1.0, 2.0, 0.5))
        ok = [s for s in probe.states if s["ok"]]
        assert ok and all(s["epoch"] == 7 and 0 <= s["age_s"] <= 0.6 for s in ok)
        pose = probe.poses[-1]
        assert pose.header.frame_id == "map"
        assert math.isclose(pose.pose.position.x, 1.0) and math.isclose(pose.pose.position.y, 2.0)
        q = pose.pose.orientation
        assert math.isclose(pp.yaw_of(q.x, q.y, q.z, q.w), 0.5, abs_tol=1e-6)
        rate = len(probe.states) / 3.0
        assert 3.5 <= rate <= 6.5, f"state rate {rate:.2f} Hz, 5 Hz expected"
    finally:
        probe.close()
        _stop(proc)
    assert epoch_file.read_text(encoding="utf-8") == "7\n"


def test_a_slam_reset_through_the_node_increments_the_epoch_and_drops_older_poses(tmp_path):
    srv_mod = pytest.importorskip("slam_toolbox.srv", reason="slam_toolbox interfaces are not installed")
    from std_srvs.srv import Trigger
    epoch_file = tmp_path / "epoch"
    proc = _node_proc(tmp_path, epoch_file)
    probe = _Probe()
    resets = []

    def on_slam_reset(_req, res):
        resets.append(time.monotonic())
        res.result = 0
        return res

    probe.node.create_service(srv_mod.Reset, "/test_slam/reset", on_slam_reset)
    client = probe.node.create_client(Trigger, "/hive/localization/reset")
    try:
        probe.run(2.0, tf=(0.5, 0.5, 0.0))
        assert any(s["ok"] and s["epoch"] == 1 for s in probe.states)
        assert client.wait_for_service(timeout_sec=5.0)
        before = probe.node.get_clock().now()
        future = client.call_async(Trigger.Request())
        end = time.monotonic() + 10
        while not future.done() and time.monotonic() < end:
            probe.ex.spin_once(timeout_sec=0.05)
        assert future.result().success and future.result().message == "SLAM reset: epoch 2"
        assert len(resets) == 1
        probe.states.clear()
        probe.run(1.0, tf=(0.5, 0.5, 0.0, 0.0, before))  # transforms stamped before the reset: the old map
        assert probe.states and not any(s["ok"] for s in probe.states)
        assert any(s["age_s"] is not None and s["age_s"] < 0.6 for s in probe.states)  # fresh, yet refused
        assert all(s["epoch"] == 2 for s in probe.states)
        probe.states.clear()
        probe.run(2.0, tf=(0.5, 0.5, 0.0))
        assert any(s["ok"] and s["epoch"] == 2 for s in probe.states)
    finally:
        probe.close()
        _stop(proc)
    assert epoch_file.read_text(encoding="utf-8") == "2\n"


def test_a_reset_without_slam_leaves_the_epoch(tmp_path):
    from std_srvs.srv import Trigger
    epoch_file = tmp_path / "epoch"
    proc = _node_proc(tmp_path, epoch_file)
    probe = _Probe()
    client = probe.node.create_client(Trigger, "/hive/localization/reset")
    try:
        assert client.wait_for_service(timeout_sec=5.0)
        future = client.call_async(Trigger.Request())
        end = time.monotonic() + 10
        while not future.done() and time.monotonic() < end:
            probe.ex.spin_once(timeout_sec=0.05)
        print("REJECTED: " + future.result().message)
        assert not future.result().success and "epoch unchanged" in future.result().message
    finally:
        probe.close()
        _stop(proc)
    assert epoch_file.read_text(encoding="utf-8") == "1\n"


def test_node_refuses_to_start_on_a_corrupt_epoch_file(tmp_path):
    epoch_file = tmp_path / "epoch"
    epoch_file.write_text("seven\n", encoding="utf-8")
    proc = _node_proc(tmp_path, epoch_file)
    try:
        out, _ = proc.communicate(timeout=20)
    finally:
        _stop(proc)
    assert proc.returncode != 0 and "epoch" in out
