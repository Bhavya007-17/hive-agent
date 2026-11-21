#!/usr/bin/env python3
"""Send one skill goal straight to a robot's instance agent (Phase A5): an rclpy ExecuteSkill action client in the
Hive domain, with no Executive and no planner in between.

    python3 scripts/skill_goal.py <robot_id> <skill> '<params json>' [--timeout S] [--out FILE]
    e.g. python3 scripts/skill_goal.py sim_amr_01 scan_route '{"route_id": "pickup_corridor"}'

First /hive/fleet_control reset opens a new run (an instance rejects a goal of an older run as stale_run), then one
hive.task-envelope.v1 goes to /<robot_id>/execute_skill; every feedback message and the result are printed. The
first line labels the robot from its fleet entry: SIM (sim: true) and EMULATED (emulated: true) are never hardware.
The caller sets the Hive environment (scripts/ros_local_env.sh, ~/hive_ws/install/setup.bash, ROS_DOMAIN_ID = the
Hive domain). Exit status: 0 succeeded, 1 any other outcome or no answer, 2 usage.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fleet  # noqa: E402

ROOT = HERE.parent
ACTION_SUFFIX = "execute_skill"


def evidence_label(robot):
    """What the robot's answers are, from its fleet entry; a sim or emulated robot is never called hardware."""
    if robot.get("sim", False):
        return "SIM (Gazebo simulation, not hardware)"
    if robot.get("emulated", False):
        return "EMULATED (laptop emulator, not hardware)"
    return "HARDWARE"


def envelope(robot_id, skill, params, run_id, attempt_id, timeout_s):
    return {"schema_version": "hive.task-envelope.v1", "run_id": run_id, "mission_id": "skill-goal", "revision": 1,
            "task_id": "t1", "attempt_id": attempt_id, "robot_id": robot_id, "skill": skill, "params": params,
            "timeout_s": timeout_s}


def parse_params(text):
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"params are not JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"params must be a JSON object, got {type(value).__name__}")
    return value


def _fleet_robot(robot_id):
    profile = fleet.resolve_profile(os.environ, ROOT / ".env")
    data = fleet.load_fleet(ROOT / f"fleet.{profile}.yaml")
    robot = next((r for r in data["robots"] if r["id"] == robot_id), None)
    if robot is None:
        raise fleet.FleetError(f"{robot_id} is not in fleet.{profile}.yaml")
    return profile, robot


def run(robot_id, skill, params, timeout_s):
    import rclpy
    from rclpy.action import ActionClient
    from hive_interfaces.action import ExecuteSkill
    from hive_interfaces.srv import FleetControl

    rclpy.init()
    node = rclpy.create_node(f"skill_goal_{os.getpid()}")
    try:
        control = node.create_client(FleetControl, "/hive/fleet_control")
        if not control.wait_for_service(timeout_sec=10.0):
            return {"status": "no_answer", "error": "/hive/fleet_control does not answer"}
        run_id = f"skill-goal-{int(time.time() * 1000)}"
        request = FleetControl.Request(command="reset", args_json=json.dumps({"run_id": run_id, "faults": []}))
        future = control.call_async(request)
        rclpy.spin_until_future_complete(node, future, timeout_sec=20.0)
        if not (future.done() and future.result() is not None and future.result().ok):
            return {"status": "no_answer", "error": f"fleet_control reset failed: {future.result()!r}"}
        print(f"reset: run {run_id}", flush=True)

        client = ActionClient(node, ExecuteSkill, f"/{robot_id}/{ACTION_SUFFIX}")
        if not client.wait_for_server(timeout_sec=10.0):
            return {"status": "no_answer", "error": f"/{robot_id}/{ACTION_SUFFIX} has no server"}
        attempt = f"{run_id}-a1"
        env = envelope(robot_id, skill, params, run_id, attempt, timeout_s)
        goal = ExecuteSkill.Goal(run_id=run_id, attempt_id=attempt, robot_id=robot_id, skill=skill,
                                 envelope_json=json.dumps(env))
        started = time.monotonic()

        def on_feedback(message):
            fb = message.feedback
            print(f"feedback +{time.monotonic() - started:.2f}s: phase {fb.phase} progress {fb.progress:.2f}",
                  flush=True)

        sent = client.send_goal_async(goal, feedback_callback=on_feedback)
        rclpy.spin_until_future_complete(node, sent, timeout_sec=10.0)
        handle = sent.result() if sent.done() else None
        if handle is None or not handle.accepted:
            return {"status": "rejected", "error": "the goal was not accepted"}
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result_future, timeout_sec=timeout_s + 30.0)
        if not result_future.done():
            return {"status": "no_answer", "error": f"no result within {timeout_s + 30.0:g} s"}
        r = result_future.result().result
        return {"status": r.status, "error_code": r.error_code, "error_message": r.error_message,
                "result": json.loads(r.result_json or "null"), "observations": json.loads(r.observations_json or "null"),
                "seconds": round(time.monotonic() - started, 2)}
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="skill_goal.py", description=__doc__.splitlines()[0])
    parser.add_argument("robot_id")
    parser.add_argument("skill")
    parser.add_argument("params")
    parser.add_argument("--timeout", type=float, default=60.0, help="the envelope's timeout_s (default 60)")
    parser.add_argument("--out", help="also write the outcome as JSON to this file")
    args = parser.parse_args(argv)
    try:
        params = parse_params(args.params)
        profile, robot = _fleet_robot(args.robot_id)
    except (ValueError, fleet.FleetError) as exc:
        print(f"skill_goal.py: {exc}", file=sys.stderr)
        return 2
    label = evidence_label(robot)
    print(f"{label}: {args.robot_id} ({profile} profile), skill {args.skill}, params {json.dumps(params)}", flush=True)
    outcome = {"label": label, "robot_id": args.robot_id, "profile": profile, "skill": args.skill, "params": params,
               **run(args.robot_id, args.skill, params, args.timeout)}
    print(json.dumps(outcome, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(outcome, indent=1) + "\n", encoding="utf-8")
    print(f"{label.split()[0]} {args.robot_id} {args.skill}: {outcome['status']}")
    return 0 if outcome["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
