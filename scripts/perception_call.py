#!/usr/bin/env python3
"""Phase B2: talk to one robot's perception node from the shell, in the car's domain (`source scripts/ros_env.sh
<id>` and the workspace overlay first; no emulator truth, both profiles).

    perception_call.py detect "red box" [--repeat N]      one /hive/perception/detect per repeat; prints each answer
    perception_call.py track start <detection id> | stop  /hive/perception/track
    perception_call.py state [--seconds S]                /hive/perception/state for S seconds: rate, fps, frame age
    perception_call.py stats [--seconds S] [--queries Q]  fps over S seconds of state and the latency of each detect
                                                          of Q queries (the desktop gate: fps >= 8, latency <= 300 ms)

Prints JSON lines; the last line of stats is a summary. Exit status: 0 ok, 1 a call failed or timed out, 2 usage.
"""
import argparse
import json
import os
import statistics
import sys
import time

import rclpy
from rclpy.executors import SingleThreadedExecutor

STATE, DETECT, TRACK = "/hive/perception/state", "/hive/perception/detect", "/hive/perception/track"
CALL_TIMEOUT_S = 30.0


class Client:
    def __init__(self):
        from hive_interfaces.srv import FleetControl
        from std_msgs.msg import String
        rclpy.init(args=[])
        self.node = rclpy.create_node(f"perception_call_{os.getpid()}", enable_rosout=False,
                                      start_parameter_services=False)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.FleetControl = FleetControl
        self.states = []
        self.node.create_subscription(String, STATE, lambda m: self.states.append((time.time(), json.loads(m.data))),
                                      10)
        self.clients = {name: self.node.create_client(FleetControl, name) for name in (DETECT, TRACK)}

    def spin(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.ex.spin_once(timeout_sec=0.05)

    def call(self, service, command, args):
        client = self.clients[service]
        if not client.wait_for_service(timeout_sec=10.0):
            raise TimeoutError(f"{service} is not served in this domain")
        t0 = time.monotonic()
        future = client.call_async(self.FleetControl.Request(command=command, args_json=json.dumps(args)))
        end = t0 + CALL_TIMEOUT_S
        while not future.done() and time.monotonic() < end:
            self.ex.spin_once(timeout_sec=0.02)
        if not future.done():
            raise TimeoutError(f"{service} {command}: no answer within {CALL_TIMEOUT_S:g} s")
        res = future.result()
        return res.ok, json.loads(res.result_json), round((time.monotonic() - t0) * 1000, 1)


def main(argv=None):
    p = argparse.ArgumentParser(prog="perception_call.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("query")
    d.add_argument("--repeat", type=int, default=1)
    t = sub.add_parser("track")
    t.add_argument("action", choices=("start", "stop"))
    t.add_argument("id", nargs="?")
    s = sub.add_parser("state")
    s.add_argument("--seconds", type=float, default=3.0)
    st = sub.add_parser("stats")
    st.add_argument("--seconds", type=float, default=20.0)
    st.add_argument("--queries", nargs="+", default=["box"])
    args = p.parse_args(argv)
    c = Client()
    try:
        if args.cmd == "detect":
            ok_all = True
            for _ in range(args.repeat):
                ok, body, ms = c.call(DETECT, "detect", {"query": args.query})
                print(json.dumps({"ok": ok, "round_trip_ms": ms, **body}))
                ok_all &= ok
            return 0 if ok_all else 1
        if args.cmd == "track":
            if args.action == "start" and not args.id:
                p.error("track start needs a detection id")
            ok, body, ms = c.call(TRACK, args.action, {"id": args.id} if args.id else {})
            print(json.dumps({"ok": ok, "round_trip_ms": ms, **body}))
            return 0 if ok else 1
        c.spin(args.seconds)
        if args.cmd == "state":
            for when, s in c.states:
                print(json.dumps({"received": round(when, 3), **s}))
            return 0 if c.states else 1
        latencies = []
        for q in args.queries:
            ok, body, ms = c.call(DETECT, "detect", {"query": q})
            print(json.dumps({"ok": ok, "round_trip_ms": ms, "query": q,
                              "latency_ms": body.get("latency_ms"), "detections": len(body.get("detections", [])),
                              "image": body.get("image"), "error": body.get("error")}))
            if ok:
                latencies.append(ms)
        states = [s for _, s in c.states if not s.get("error")]
        fps = [s["fps"] for s in states]
        ages = [s["frame_age_s"] for s in states if s.get("frame_age_s") is not None]
        rate = (len(c.states) - 1) / (c.states[-1][0] - c.states[0][0]) if len(c.states) > 1 else 0.0
        summary = {"summary": True, "states": len(c.states), "state_hz": round(rate, 2),
                   "fps_median": statistics.median(fps) if fps else None, "fps_min": min(fps) if fps else None,
                   "frame_age_median_s": statistics.median(ages) if ages else None,
                   "detect_round_trip_ms": latencies,
                   "detect_round_trip_max_ms": max(latencies) if latencies else None,
                   "backend": states[-1]["backend"] if states else None,
                   "emulated": states[-1]["emulated"] if states else None}
        print(json.dumps(summary))
        return 0 if states and latencies else 1
    except TimeoutError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        return 1
    finally:
        c.node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
