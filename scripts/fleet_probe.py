#!/usr/bin/env python3
"""The agent fleet of the active profile, seen from the Hive domain (rclpy, no ros2 daemon).

    python3 scripts/fleet_probe.py plan [--robots ID...]        eval-safe FLEET_PROFILE / HIVE_DOMAIN_ID / FLEET_ROBOTS
                                                                (the whole fleet, or the named robots in its order)
    python3 scripts/fleet_probe.py servers <robot>... [--expect N]   action servers of /<robot>/execute_skill
    python3 scripts/fleet_probe.py ready <robot>... [--timeout S]    wait: fleet_control status all available and
                                                                    every /<robot>/agent/describe has no problem
    python3 scripts/fleet_probe.py status                       one /hive/fleet_control status, as JSON
    python3 scripts/fleet_probe.py describe <robot>             one /<robot>/agent/describe, as JSON

Every command but plan needs ROS_DOMAIN_ID (the Hive domain) and a sourced ROS + hive_interfaces environment.
Exit status: 0 ok, 1 not as expected / not ready, 2 usage or the query could not run.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import fleet

DISCOVERY_S = 2.0


def plan(root, environ, robots=None):
    """Eval-safe lines naming the active profile, the Hive domain and the fleet's robots (placeholders refused).

    robots None plans the whole fleet; a list plans only those robots, in the fleet file's order. A name the fleet
    file does not have, a name given twice or an empty list is refused: a robot is never dropped or added silently."""
    profile = fleet.resolve_profile(environ, Path(root) / ".env")
    data = fleet.load_fleet(Path(root) / f"fleet.{profile}.yaml")
    problems = fleet.validate_fleet(data, profile)
    if problems:
        raise fleet.FleetError(f"fleet.{profile}.yaml does not validate: " + "; ".join(problems))
    ids = [robot["id"] for robot in data["robots"]]
    if robots is not None:
        wanted = list(robots)
        if not wanted:
            raise fleet.FleetError("--robots names no robot")
        twice = sorted({rid for rid in wanted if wanted.count(rid) > 1})
        if twice:
            raise fleet.FleetError("--robots names " + ", ".join(twice) + " twice")
        unknown = [rid for rid in wanted if rid not in ids]
        if unknown:
            raise fleet.FleetError(f"fleet.{profile}.yaml has no robot " + ", ".join(unknown))
    robots = ids if robots is None else [rid for rid in ids if rid in wanted]
    for rid in robots:
        fleet.robot_env(data, profile, rid)  # refuses a placeholder
    return [f"FLEET_PROFILE={profile}", f"HIVE_DOMAIN_ID={data['hive_domain_id']}", f"FLEET_ROBOTS=\"{' '.join(robots)}\""]


class Graph:
    def __init__(self):
        import rclpy

        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node("hive_fleet_probe")

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown()

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

    def server_counts(self, robots):
        from rclpy.action import get_action_server_names_and_types_by_node

        counts = {rid: 0 for rid in robots}
        for name, namespace in self.node.get_node_names_and_namespaces():
            for action, _types in get_action_server_names_and_types_by_node(self.node, name, namespace):
                for rid in robots:
                    if action == f"/{rid}/execute_skill":
                        counts[rid] += 1
        return counts

    def call(self, srv_type, name, request, timeout):
        client = self.node.create_client(srv_type, name)
        try:
            if not client.wait_for_service(timeout_sec=timeout):
                raise TimeoutError(f"{name} is not on the graph")
            fut = client.call_async(request)
            end = time.monotonic() + timeout
            while not fut.done():
                if time.monotonic() > end:
                    raise TimeoutError(f"{name}: no reply within {timeout} s")
                self.rclpy.spin_once(self.node, timeout_sec=0.05)
            return fut.result()
        finally:
            self.node.destroy_client(client)

    def fleet_status(self, timeout=10.0):
        from hive_interfaces.srv import FleetControl

        req = FleetControl.Request()
        req.command, req.args_json = "status", "{}"
        reply = self.call(FleetControl, "/hive/fleet_control", req, timeout)
        return reply.ok, json.loads(reply.result_json or "{}")

    def describe(self, robot, timeout=10.0):
        from std_srvs.srv import Trigger

        reply = self.call(Trigger, f"/{robot}/agent/describe", Trigger.Request(), timeout)
        if not reply.success:
            raise RuntimeError(reply.message)
        return json.loads(reply.message)


def _ready(graph, robots, timeout):
    end, why = time.monotonic() + timeout, "nothing asked yet"
    while time.monotonic() < end:
        try:
            ok, status = graph.fleet_status(timeout=5.0)
            robots_st = status.get("robots", {}) if ok else {}
            waiting = [rid for rid in robots if not robots_st.get(rid, {}).get("available")]
            if not ok or waiting:
                why = f"fleet_control status: not available {waiting or status}"
            else:
                models = {rid: graph.describe(rid, timeout=5.0) for rid in robots}
                problems = {rid: m["health"]["problems"] for rid, m in models.items() if m["health"]["problems"]}
                if not problems:
                    return True, {"status": status, "digests": {rid: m["body_digest"] for rid, m in models.items()}}
                why = f"describe problems {problems}"
        except Exception as exc:  # noqa: BLE001 - not ready yet; say why at the end
            why = f"{type(exc).__name__}: {exc}"
        time.sleep(0.5)
    return False, {"waiting": why}


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(prog="fleet_probe.py")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)
    plan_cmd = sub.add_parser("plan")
    plan_cmd.add_argument("--robots", nargs="+")
    servers = sub.add_parser("servers")
    servers.add_argument("robots", nargs="+")
    servers.add_argument("--expect", type=int)
    ready = sub.add_parser("ready")
    ready.add_argument("robots", nargs="+")
    ready.add_argument("--timeout", type=float, default=60.0)
    sub.add_parser("status")
    describe = sub.add_parser("describe")
    describe.add_argument("robot")
    args = parser.parse_args(argv)
    if args.command == "plan":
        try:
            print("\n".join(plan(args.root, environ, args.robots)))
        except fleet.FleetError as exc:
            print(f"fleet_probe.py: {exc}", file=sys.stderr)
            return 1
        return 0
    if not environ.get("ROS_DOMAIN_ID", "").isdigit():
        print("fleet_probe.py: ROS_DOMAIN_ID must be set", file=sys.stderr)
        return 2
    graph = Graph()
    try:
        graph.spin_for(DISCOVERY_S)
        if args.command == "servers":
            counts = graph.server_counts(args.robots)
            for rid, count in counts.items():
                print(f"/{rid}/execute_skill: {count} action server(s)")
            return 0 if args.expect is None or all(c == args.expect for c in counts.values()) else 1
        if args.command == "ready":
            ok, info = _ready(graph, args.robots, args.timeout)
            print(json.dumps(info, indent=2, sort_keys=True))
            return 0 if ok else 1
        if args.command == "status":
            ok, status = graph.fleet_status()
            print(json.dumps(status, indent=2, sort_keys=True))
            return 0 if ok else 1
        print(json.dumps(graph.describe(args.robot), indent=2, sort_keys=True))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"fleet_probe.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    finally:
        graph.close()


if __name__ == "__main__":
    sys.exit(main())
