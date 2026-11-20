"""read_newer: an AgenticROS read returns the topic's LATEST message (two reads within one sensor period return the
same scan, seen on the emulated lidar), so a read step re-reads until the header stamp is newer than the last one
seen, within its own timeout; without a newer message it raises NoNewMessage (SENSOR_STALE), never the old one."""
import asyncio
from types import SimpleNamespace

import pytest

from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError
from hive_agent.skills import reading


def msg(sec, nsec=0):
    return {"header": {"stamp": {"sec": sec, "nanosec": nsec}}, "ranges": [1.0]}


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.t += s


class Car:
    def __init__(self, messages, clock, cost_s=0.01):
        self.messages, self.clock, self.cost_s, self.timeouts = list(messages), clock, cost_s, []

    async def read(self, topic, mtype, timeout_ms):
        self.timeouts.append(timeout_ms)
        self.clock.t += self.cost_s
        item = self.messages.pop(0) if len(self.messages) > 1 else self.messages[0]
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(message=item, truncated=False)


def newer(car, clock, after, timeout_ms=700):
    return asyncio.run(reading.read_newer(car, "/scan", "t", timeout_ms, after=after, clock=clock, sleep=clock.sleep))


def test_the_first_read_takes_any_message():
    clock = Clock()
    car = Car([msg(5)], clock)
    assert newer(car, clock, None).message == msg(5) and len(car.timeouts) == 1


def test_a_repeated_message_is_read_again_until_a_newer_one():
    clock = Clock()
    car = Car([msg(5), msg(5), msg(5, 1)], clock)
    assert newer(car, clock, (5, 0)).message == msg(5, 1)
    assert len(car.timeouts) == 3
    assert car.timeouts[0] == 700 and car.timeouts[1] < car.timeouts[0]  # the remaining time, never more


def test_an_older_message_is_not_new():
    clock = Clock()
    car = Car([msg(4), msg(6)], clock)
    assert newer(car, clock, (5, 0)).message == msg(6)


def test_only_old_messages_within_the_timeout_is_no_new_message():
    clock = Clock()
    car = Car([msg(5)], clock)
    with pytest.raises(reading.NoNewMessage) as info:
        newer(car, clock, (5, 0))
    assert "/scan" in str(info.value) and "(5, 0)" in str(info.value)
    assert clock.t - 100.0 <= 0.7 + reading.RETRY_S + 0.02  # bounded by the step's timeout


def test_a_message_without_a_stamp_is_returned_for_the_caller_to_judge():
    clock = Clock()
    car = Car([{"data": 1}], clock)
    assert newer(car, clock, (5, 0)).message == {"data": 1}


def test_read_errors_propagate():
    clock = Clock()
    err = AgenticRosError(COMMAND_EXPIRED, "ros2_subscribe_once", "Timeout waiting for message")
    with pytest.raises(AgenticRosError):
        newer(Car([err], clock), clock, None)


def test_stamp_of():
    assert reading.stamp_of(msg(3, 7)) == (3, 7)
    assert reading.stamp_of({"header": {}}) is None and reading.stamp_of(None) is None
