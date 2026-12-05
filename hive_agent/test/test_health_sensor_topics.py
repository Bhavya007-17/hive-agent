"""B4 desktop gate (2026-12-05): the health poller checks an image sensor through a small topic its driver publishes
with every frame, never the image itself. A read is a rosbridge subscription on the car's link, and rosbridge keeps
its reader alive after the unsubscribe; the real camera car's RealSense publishes RELIABLE + TRANSIENT_LOCAL, so one
read of the colour and the raw depth image made the car send both again over the lab Wi-Fi for the rest of the
session, and the aligned depth perception reads stopped arriving.

The check topic of an image sensor: its own info_topic when the body knows it; for the camera, the info topic of a
depth stream registered to it (depth.registered_info_topic) when that stream is a distinct one (registered_topic is
not depth.topic: an align filter that needs every colour frame); otherwise the image (the laptop emulator's camera)."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from hive_agent.body import load_body
from hive_agent.core.instance import CAMERA_INFO_TYPE, body_sensors

IMAGE = "sensor_msgs/msg/Image"
SCAN = "sensor_msgs/msg/LaserScan"
ROBOTS = Path(__file__).resolve().parents[2] / "robots"


def fake_body(sensors, facts):
    return SimpleNamespace(summary=lambda: {"sensors": [{"id": sid, "kind": kind} for sid, kind in sensors]},
                           facts={key: SimpleNamespace(value=value) for key, value in facts.items()})


RGBD = {"camera.topic": "/c/color/image_raw", "camera.type": IMAGE,
        "depth.topic": "/c/depth/image_rect_raw", "depth.type": IMAGE,
        "depth.info_topic": "/c/depth/camera_info",
        "depth.registered_topic": "/c/aligned/image_raw", "depth.registered_info_topic": "/c/aligned/camera_info"}


def test_an_rgbd_body_is_checked_through_camera_info_never_the_images():
    body = fake_body((("camera", "camera"), ("depth", "depth")), RGBD)
    assert body_sensors(body) == (("camera", "/c/aligned/camera_info", CAMERA_INFO_TYPE),
                                  ("depth", "/c/depth/camera_info", CAMERA_INFO_TYPE))


def test_a_camera_whose_registered_depth_is_the_raw_depth_is_read_as_before():
    facts = dict(RGBD, **{"depth.registered_topic": "/c/depth/image_rect_raw",
                          "depth.registered_info_topic": "/c/depth/camera_info"})
    body = fake_body((("camera", "camera"), ("depth", "depth")), facts)
    assert body_sensors(body)[0] == ("camera", "/c/color/image_raw", IMAGE)


def test_an_image_sensor_without_a_known_info_topic_is_read_as_before():
    facts = {"camera.topic": "/c/color/image_raw", "camera.type": IMAGE}
    body = fake_body((("camera", "camera"),), facts)
    assert body_sensors(body) == (("camera", "/c/color/image_raw", IMAGE),)
    facts = dict(RGBD, **{"depth.info_topic": None, "depth.registered_info_topic": None})
    body = fake_body((("camera", "camera"), ("depth", "depth")), facts)
    assert body_sensors(body) == (("camera", "/c/color/image_raw", IMAGE), ("depth", "/c/depth/image_rect_raw", IMAGE))


def test_a_small_sensor_topic_is_read_itself():
    body = fake_body((("lidar", "lidar"),), {"lidar.topic": "/scan", "lidar.type": SCAN, "lidar.info_topic": "/x"})
    assert body_sensors(body) == (("lidar", "/scan", SCAN),)


def test_a_sensor_without_topic_or_type_is_left_out():
    body = fake_body((("camera", "camera"), ("depth", "depth")), {"camera.topic": "/c", "camera.type": None})
    assert body_sensors(body) == ()


@pytest.mark.parametrize("profile, camera, depth", [
    ("desktop", ("/camera/camera/aligned_depth_to_color/camera_info", CAMERA_INFO_TYPE),
     ("/camera/camera/depth/camera_info", CAMERA_INFO_TYPE)),
    ("laptop", ("/camera/camera/color/image_raw", IMAGE), ("/camera/camera/depth/camera_info", CAMERA_INFO_TYPE)),
])
def test_the_real_camera_car_on_both_profiles(profile, camera, depth):
    checks = {sid: (topic, mtype) for sid, topic, mtype in body_sensors(load_body(ROBOTS, "camera_01", profile))}
    assert checks == {"camera": camera, "depth": depth}
