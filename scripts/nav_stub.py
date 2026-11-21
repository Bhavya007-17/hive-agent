#!/usr/bin/env python3
"""A stand-in Nav2 NavigateToPose action server for the A6 cancel probe (test only). It moves nothing and publishes
no velocity: it only shows whether a cancel request reaches the action server.

    nav_stub.py serve [--action NAME] [--run-s S]   accept every goal, run it S seconds with feedback, accept every
                                                    cancel; one JSON line per event on stdout
    nav_stub.py control [--action NAME]             positive control: a plain rclpy client sends one goal and
                                                    cancels it after 1.5 s; exit 0 only if the goal ends CANCELED

Events (serve): ready, goal_received {frame, x, y}, goal_executing {goal_id}, cancel_requested {goal_id},
goal_end {goal_id, state: CANCELED|SUCCEEDED, after_s}. Every line carries ts (wall clock, s).
Run it with the car's ROS environment (scripts/ros_local_env.sh and the car's ROS_DOMAIN_ID).
"""
import argparse
import json
import sys
import time

CONTROL_CANCEL_AFTER_S = 1.5


def emit(event, **fields):
    print(json.dumps({"ts": round(time.time(), 3), "event": event, **fields}), flush=True)


def serve(action, run_s):
    import rclpy
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionServer, CancelResponse, GoalResponse
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node

    def on_goal(request):
        p = request.pose.pose.position
        emit("goal_received", frame=request.pose.header.frame_id, x=p.x, y=p.y)
        return GoalResponse.ACCEPT

    def on_cancel(handle):
        emit("cancel_requested", goal_id=bytes(handle.goal_id.uuid).hex())
        return CancelResponse.ACCEPT

    def execute(handle):
        gid = bytes(handle.goal_id.uuid).hex()
        emit("goal_executing", goal_id=gid)
        start = time.monotonic()
        while time.monotonic() - start < run_s:
            if handle.is_cancel_requested:
                handle.canceled()
                emit("goal_end", goal_id=gid, state="CANCELED", after_s=round(time.monotonic() - start, 3))
                return NavigateToPose.Result()
            feedback = NavigateToPose.Feedback()
            feedback.distance_remaining = float(run_s - (time.monotonic() - start))
            handle.publish_feedback(feedback)
            time.sleep(0.1)
        handle.succeed()
        emit("goal_end", goal_id=gid, state="SUCCEEDED", after_s=round(time.monotonic() - start, 3))
        return NavigateToPose.Result()

    rclpy.init()
    node = Node("nav_stub")
    ActionServer(node, NavigateToPose, action, execute, goal_callback=on_goal, cancel_callback=on_cancel)
    emit("ready", action=node.resolve_topic_name(action))
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()
    return 0


def control(action):
    import rclpy
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import NavigateToPose
    from rclpy.action import ActionClient
    from rclpy.node import Node

    rclpy.init()
    node = Node("nav_stub_control")
    client = ActionClient(node, NavigateToPose, action)
    try:
        if not client.wait_for_server(timeout_sec=10.0):
            emit("control", ok=False, reason="no action server")
            return 1
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        sent = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, sent, timeout_sec=5.0)
        handle = sent.result()
        if handle is None or not handle.accepted:
            emit("control", ok=False, reason="goal not accepted")
            return 1
        time.sleep(CONTROL_CANCEL_AFTER_S)
        rclpy.spin_until_future_complete(node, handle.cancel_goal_async(), timeout_sec=5.0)
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(node, result, timeout_sec=10.0)
        status = result.result().status if result.done() else None
        ok = status == GoalStatus.STATUS_CANCELED
        emit("control", ok=ok, status=status)
        return 0 if ok else 1
    finally:
        rclpy.try_shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--action", default="navigate_to_pose")
    s.add_argument("--run-s", type=float, default=15.0)
    c = sub.add_parser("control")
    c.add_argument("--action", default="navigate_to_pose")
    args = parser.parse_args(argv)
    return serve(args.action, args.run_s) if args.cmd == "serve" else control(args.action)


if __name__ == "__main__":
    sys.exit(main())
