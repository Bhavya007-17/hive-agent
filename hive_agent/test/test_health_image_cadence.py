"""B4 desktop gate (2026-12-05): the health poller reads an image sensor's topic at most every
IMAGE_CHECK_PERIOD_S while its last check passed. Every read is a new rosbridge subscription; the car's RealSense
publishes RELIABLE + TRANSIENT_LOCAL, so each one made the car resend its image history reliably over the lab Wi-Fi,
every POLL_PERIOD_S, and the best-effort depth frames perception reads stopped arriving (perception stale, every
move refused). Small topics (guard state, a laser scan) are still read every poll; a failed image check is read
again at the next poll."""
import asyncio

from hive_agent.core import health as hl

IMAGE = "sensor_msgs/msg/Image"
SCAN = "sensor_msgs/msg/LaserScan"
SENSORS = (("camera", "/cam/image", IMAGE), ("depth", "/cam/depth", IMAGE), ("lidar", "/scan", SCAN))


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


class FakeClient:
    pid = 4242

    def __init__(self, failing=()):
        self.reads = []
        self.failing = set(failing)

    async def read(self, topic, mtype, timeout_ms):
        self.reads.append(topic)
        if topic in self.failing:
            raise RuntimeError("Timeout waiting for message on " + topic)
        if topic == hl.GUARD_STATE_TOPIC:
            return type("Read", (), {"message": {"data": '{"mode": "idle"}'}})()
        return type("Read", (), {"message": {}})()


def poll(client, clock, previous=None):
    return asyncio.run(hl.poll_once(client, SENSORS, guarded=True, clock=clock, previous=previous))


def test_the_first_poll_reads_every_sensor_and_the_guard():
    client, clock = FakeClient(), Clock()
    snap = poll(client, clock)
    assert sorted(client.reads) == sorted(["/cam/image", "/cam/depth", "/scan", hl.GUARD_STATE_TOPIC])
    assert all(c.ok for c in snap.sensors.values())


def test_a_passing_image_check_is_reused_within_the_period_and_small_topics_are_read_again():
    client, clock = FakeClient(), Clock()
    first = poll(client, clock)
    client.reads.clear()
    clock.t += hl.POLL_PERIOD_S
    second = poll(client, clock, previous=first)
    assert sorted(client.reads) == sorted(["/scan", hl.GUARD_STATE_TOPIC])
    assert second.sensors["camera"].ok and second.sensors["depth"].ok
    assert second.sensor_read_at["camera"] == first.sensor_read_at["camera"]


def test_an_image_sensor_is_read_again_once_the_period_has_passed():
    client, clock = FakeClient(), Clock()
    snap = poll(client, clock)
    while True:
        clock.t += hl.POLL_PERIOD_S
        client.reads.clear()
        snap = poll(client, clock, previous=snap)
        if "/cam/image" in client.reads:
            break
        assert clock.t - 100.0 < hl.IMAGE_CHECK_PERIOD_S
    assert clock.t - 100.0 >= hl.IMAGE_CHECK_PERIOD_S
    assert "/cam/depth" in client.reads


def test_a_failed_image_check_is_read_again_at_the_next_poll():
    clock = Clock()
    client = FakeClient(failing={"/cam/depth"})
    first = poll(client, clock)
    assert not first.sensors["depth"].ok and "Timeout waiting" in first.sensors["depth"].error
    client.failing.clear()
    client.reads.clear()
    clock.t += hl.POLL_PERIOD_S
    second = poll(client, clock, previous=first)
    assert "/cam/depth" in client.reads and "/cam/image" not in client.reads
    assert second.sensors["depth"].ok


def test_no_reuse_after_the_server_was_down():
    clock = Clock()
    alive = poll(FakeClient(), clock)
    down = asyncio.run(hl.poll_once(None, SENSORS, guarded=True, clock=clock, previous=alive))
    assert not down.sensors["camera"].ok
    client = FakeClient()
    clock.t += hl.POLL_PERIOD_S
    poll(client, clock, previous=down)
    assert "/cam/image" in client.reads and "/cam/depth" in client.reads


def test_the_period_is_longer_than_a_poll():
    assert hl.IMAGE_CHECK_PERIOD_S >= 10 * hl.POLL_PERIOD_S
    assert IMAGE in hl.IMAGE_TYPES and SCAN not in hl.IMAGE_TYPES
