#!/usr/bin/env python3
"""A0E spike: one process, one rclpy Context per ROS domain, one executor thread per context.

    spike_domains.py <hold_seconds> <domain_id> [<domain_id> ...]

Context i joins the i-th domain id and publishes std_msgs/String on /spike_ctx_<i> at 5 Hz.
scripts/spike_domains_check.sh judges it: each topic must be visible only in its own domain.
"""
import os
import signal
import sys
import threading

import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from std_msgs.msg import String


def spin(executor):
    try:
        executor.spin()
    except ExternalShutdownException:
        pass


def start(index, domain_id):
    context = Context()
    rclpy.init(context=context, domain_id=domain_id)
    node = rclpy.create_node(f"spike_ctx_{index}", context=context)
    publisher = node.create_publisher(String, f"/spike_ctx_{index}", 10)
    node.create_timer(0.2, lambda: publisher.publish(String(data=f"ctx {index} in domain {domain_id}")))
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    thread = threading.Thread(target=spin, args=(executor,), name=f"spin-{index}")
    thread.start()
    return context, thread


def main(argv):
    hold_s, domains = float(argv[1]), [int(a) for a in argv[2:]]
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    started = [start(i, d) for i, d in enumerate(domains)]
    print(f"spike: pid {os.getpid()} contexts={len(started)} domains={domains}", flush=True)
    stop.wait(hold_s)
    for context, _ in started:
        context.try_shutdown()
    for _, thread in started:
        thread.join(timeout=5)


if __name__ == "__main__":
    main(sys.argv)
