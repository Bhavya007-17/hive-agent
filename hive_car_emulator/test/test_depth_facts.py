"""B2: the emulated depth stream's fact checks (car_ros._Depth) and its messages. Refusals first: the emulated depth
is the colour render's own buffer, so a depth fact that disagrees with the camera (frame, size, field of view, rate,
node), a non-16UC1 encoding, or a registered topic other than the depth topic itself is refused."""
import numpy as np
import pytest

pytest.importorskip("sensor_msgs.msg", reason="ROS 2 Python packages are not on the path")

from std_msgs.msg import Header  # noqa: E402

from hive_car_emulator.camera import CameraParams  # noqa: E402
from hive_car_emulator.car_ros import ConfigError, _Depth, _Facts  # noqa: E402

CAMERA = {"camera.node": "camera_node", "camera.frame_id": "camera", "camera.width": 640, "camera.height": 480,
          "camera.hfov_deg": 69.0, "camera.rate_hz": 5.0, "camera.encoding": "rgb8", "camera.noise_sigma": 0.0,
          "camera.mount_x_m": 0.10, "camera.mount_z_m": 0.12, "camera.pitch_down_deg": 12.0}
DEPTH = {"depth.type": "sensor_msgs/msg/Image", "depth.node": "camera_node", "depth.frame_id": "camera",
         "depth.width": 640, "depth.height": 480, "depth.hfov_deg": 69.0, "depth.rate_hz": 5.0,
         "depth.encoding": "16UC1", "depth.qos_depth": 10, "depth.topic": "/camera/camera/depth/image_rect_raw",
         "depth.info_topic": "/camera/camera/depth/camera_info",
         "depth.registered_topic": "/camera/camera/depth/image_rect_raw",
         "depth.registered_info_topic": "/camera/camera/depth/camera_info"}


class World:
    def __init__(self, facts):
        self.facts = facts

    def fact(self, car, key):
        return self.facts.get(key)


class Publisher:
    def __init__(self, topic):
        self.topic, self.sent = topic, []

    def publish(self, message):
        self.sent.append(message)


class Node:
    def __init__(self):
        self.pubs = {}

    def create_publisher(self, kind, topic, qos):
        self.pubs[topic] = Publisher(topic)
        return self.pubs[topic]


def make(**changes):
    facts = {**CAMERA, **DEPTH, **changes}
    node = Node()
    return _Depth(_Facts(World(facts), "camera_01"), node, CameraParams.from_facts(facts)), node


@pytest.mark.parametrize("key, value, expect", [
    ("depth.frame_id", "camera_depth", "depth.frame_id"),
    ("depth.width", 480, "depth.width"),
    ("depth.hfov_deg", 87.0, "depth.hfov_deg"),
    ("depth.rate_hz", 15.0, "depth.rate_hz"),
    ("depth.node", "depth_node", "depth.node"),
    ("depth.encoding", "32FC1", "16UC1"),
    ("depth.registered_topic", "/camera/camera/aligned_depth_to_color/image_raw", "depth.registered_topic"),
    ("depth.registered_info_topic", "/elsewhere", "depth.registered_info_topic"),
])
def test_depth_facts_that_break_registration_are_refused(key, value, expect):
    with pytest.raises(ConfigError, match=expect):
        make(**{key: value})


def test_depth_and_camera_info_messages():
    depth, node = make()
    header = Header(frame_id="camera")
    header.stamp.sec = 7
    depth_m = np.zeros((480, 640), np.float32)
    depth_m[100, 200] = 1.2346
    depth.publish(depth_m, header)
    image = node.pubs[DEPTH["depth.topic"]].sent[0]
    assert (image.encoding, image.width, image.height, image.step) == ("16UC1", 640, 480, 1280)
    assert image.header.stamp.sec == 7 and image.header.frame_id == "camera"
    mm = np.frombuffer(bytes(image.data), np.uint16).reshape(480, 640)
    assert mm[100, 200] == 1235 and np.count_nonzero(mm) == 1
    info = node.pubs[DEPTH["depth.info_topic"]].sent[0]
    f = CameraParams.from_facts({**CAMERA}).focal_px
    assert list(info.k) == pytest.approx([f, 0, 319.5, 0, f, 239.5, 0, 0, 1])
    assert (info.width, info.height, info.header.frame_id) == (640, 480, "camera")
