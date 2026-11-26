"""The fleet supervisor: /hive/fleet_control (hive_interfaces/srv/FleetControl) over the instance agents.

    ros2 run hive_agent fleet_supervisor --profile laptop|desktop --agent-commit <sha> --robot <id> [--robot <id>]...

It replaces the control surface of hive fake_fleet.py for real (or emulated) cars, with the same shapes:
    status     {run_id, active: {robot: attempt}, robots: {robot: instance status}, fleet}; fleet is the A9 fleet
               report block (core/report.py: kind hive_agent, the profile's evidence class, the agent commit), each
               instance status carries its capabilities. An instance that does not answer is reported with
               available false, health "unreachable: ..." and capabilities that offer nothing
    reset      {run_id, faults, world, seed}: faults empty, world "fixed" or absent, seed null or absent, no other
               arg (else ok=false, simulation-only, before any instance is asked). Every instance cancels,
               stops, adopts run_id and forgets attempts and rejections; physical beliefs stay. -> {run_id, settled}
    rejection  {attempt_id} -> {code, message} of the instance that rejected it, {} when none did
    inject_fault, truth -> ok=false, simulation-only (emulator faults go through the emulator's own channel)
It asks each instance through /<id>/agent/control. It holds no car code and no robot id literal."""
import argparse
import json
import sys
import threading
import time

from hive_agent.core import report

SIM_ONLY = ("simulation-only: {command} exists only in the fake fleet; emulator faults go through the "
            "emulator's own channel (test scripts only), never through fleet_control")
CALL_TIMEOUT_S = {"status": 1.0, "rejection": 1.0, "reset": 15.0}
RESET_ARGS = frozenset({"run_id", "faults", "world", "seed"})  # the synapse gateway's reset payload
POLL_PERIOD_S = 2.0
SPIN_JOIN_TIMEOUT_S = 5.0


class ControlError(Exception):
    """A fleet_control request that is refused; becomes ok=false with {"error": message}."""


def unreachable_status(robot_id, last, reason):
    """The status of an instance that did not answer: its last physical beliefs, never available, offering nothing."""
    base = dict(last or {"robot_id": robot_id, "location_id": None, "carried_object": None})
    base.update({"robot_id": robot_id, "health": f"unreachable: {reason}", "available": False,
                 "current_attempt_id": None, "battery_measured": False,
                 "capabilities": report.unreachable(base.get("capabilities"), reason)})
    base.pop("battery_pct", None)
    return base


class Aggregator:
    """The pure part: what fleet_control answers, given the instances' replies (dict, or an Exception).
    fleet: the fleet report block every status carries (None: none, the fake-fleet shape)."""

    def __init__(self, robot_ids, fleet=None):
        if not robot_ids or len(set(robot_ids)) != len(robot_ids):
            raise ValueError("robot ids must be given, each once")
        self.robot_ids = tuple(robot_ids)
        self.run_id = ""
        self._fleet = None if fleet is None else dict(fleet)
        self._last = {}

    def status(self, replies):
        robots = {}
        for rid in self.robot_ids:
            reply = replies.get(rid)
            if isinstance(reply, dict):
                self._last[rid] = dict(reply)
                robots[rid] = dict(reply)
            else:
                robots[rid] = unreachable_status(rid, self._last.get(rid), _reason(reply))
        active = {rid: r["current_attempt_id"] for rid, r in robots.items() if r.get("current_attempt_id")}
        out = {"run_id": self.run_id, "active": active, "robots": robots}
        return out if self._fleet is None else {**out, "fleet": dict(self._fleet)}

    @staticmethod
    def check_reset(args):
        """The run_id of a reset an agent fleet can do, else ControlError. Its cars are in one physical (or
        emulated) arena: world fixed or absent, seed null or absent, no faults, no other arg (scenario, ...)."""
        faults = args.get("faults") or []
        if faults:
            raise ControlError(f"simulation-only: faults {faults} exist only in the fake fleet; inject emulator "
                               "faults through the emulator's own control channel")
        extra = sorted(set(args) - RESET_ARGS)
        if extra:
            raise ControlError(f"simulation-only: reset arg {extra[0]} exists only in the fake fleet; an agent fleet "
                               f"takes {', '.join(sorted(RESET_ARGS))} (world fixed, seed null)")
        if "world" in args and args["world"] != "fixed":
            raise ControlError(f"simulation-only: world {args['world']!r} exists only in the fake fleet; an agent "
                               "fleet runs the fixed world, the arena its cars are in")
        if args.get("seed") is not None:
            raise ControlError(f"simulation-only: seed {args['seed']!r} exists only in the fake fleet; an agent "
                               "fleet's world is not generated")
        run_id = args.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise ControlError("reset needs a non-empty run_id")
        return run_id

    def reset(self, run_id, replies):
        settled = all(isinstance(replies.get(rid), dict) and replies[rid].get("settled") is True
                      for rid in self.robot_ids)
        self.run_id = run_id
        return {"run_id": run_id, "settled": settled}

    def rejection(self, replies):
        for rid in self.robot_ids:
            reply = replies.get(rid)
            if isinstance(reply, dict) and reply:
                return reply
        return {}


def _reason(reply):
    if reply is None:
        return "no reply"
    return str(reply) or type(reply).__name__


class Supervisor:
    """The rclpy node: /hive/fleet_control, one control client per instance, a background status poll."""

    def __init__(self, robot_ids, *, fleet=None, context=None, logger=None):
        self.agg = Aggregator(robot_ids, fleet=fleet)
        self._context = context
        self._log = logger
        self._stop = threading.Event()
        self._available = {}

    def start(self):
        import rclpy
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from hive_interfaces.srv import FleetControl

        self._FleetControl = FleetControl
        node = rclpy.create_node("hive_fleet_supervisor", context=self._context)
        self._node = node
        self._log = self._log or node.get_logger()
        group = ReentrantCallbackGroup()
        self._clients = {rid: node.create_client(FleetControl, f"/{rid}/agent/control", callback_group=group)
                         for rid in self.agg.robot_ids}
        node.create_service(FleetControl, "/hive/fleet_control", self._on_control, callback_group=group)
        self._executor = MultiThreadedExecutor(num_threads=8, context=self._context)
        self._executor.add_node(node)
        self._spin = threading.Thread(target=self._executor.spin, name="supervisor-ros", daemon=True)
        self._spin.start()
        self._poller = threading.Thread(target=self._poll, name="supervisor-poll", daemon=True)
        self._poller.start()
        self._log.info("fleet supervisor ready: /hive/fleet_control over " + ", ".join(self.agg.robot_ids))

    def shutdown(self):
        self._stop.set()
        self._executor.shutdown(timeout_sec=2.0)
        # the spin thread ends just after the executor's shutdown; a process that exits before it has ended can
        # abort in rclpy ("terminate called without an active exception"), as instance.py
        self._spin.join(timeout=SPIN_JOIN_TIMEOUT_S)
        if self._spin.is_alive():
            self._log.info(f"the ROS thread did not end within {SPIN_JOIN_TIMEOUT_S:g} s of the executor's shutdown")
        self._node.destroy_node()

    def spinning(self):
        return self._spin.is_alive()

    # ------------------------------------------------------------------ calls
    def ask_all(self, command, args):
        """{robot id: reply dict or Exception}: every instance asked at once, each within its timeout."""
        timeout = CALL_TIMEOUT_S[command]
        pending = {}
        for rid, client in self._clients.items():
            if not client.service_is_ready():
                pending[rid] = TimeoutError("control service not on the graph")
                continue
            req = self._FleetControl.Request()
            req.command, req.args_json = command, json.dumps(args)
            pending[rid] = client.call_async(req)
        deadline = time.monotonic() + timeout
        return {rid: _settle(item, deadline) for rid, item in pending.items()}

    def handle(self, command, args):
        if command == "status":
            return self.agg.status(self.ask_all("status", {}))
        if command == "reset":
            run_id = self.agg.check_reset(args)
            return self.agg.reset(run_id, self.ask_all("reset", {"run_id": run_id}))
        if command == "rejection":
            return self.agg.rejection(self.ask_all("rejection", {"attempt_id": args.get("attempt_id", "")}))
        if command in ("inject_fault", "truth"):
            raise ControlError(SIM_ONLY.format(command=command))
        raise ControlError(f"unknown command {command}")

    def _on_control(self, request, response):
        try:
            args = json.loads(request.args_json or "{}")
            if not isinstance(args, dict):
                raise ControlError("args_json must be a JSON object")
            result = self.handle(request.command, args)
            response.ok, response.result_json = True, json.dumps(result)
        except Exception as exc:  # noqa: BLE001 - every refusal is ok=false with the reason, as fake_fleet does
            text = str(exc) if isinstance(exc, ControlError) else f"{type(exc).__name__}: {exc}"
            response.ok, response.result_json = False, json.dumps({"error": text})
        return response

    def _poll(self):
        while not self._stop.wait(POLL_PERIOD_S):
            try:
                robots = self.agg.status(self.ask_all("status", {}))["robots"]
            except Exception as exc:  # noqa: BLE001
                self._log.warn(f"status poll failed: {exc!r}")
                continue
            for rid, st in robots.items():
                if self._available.get(rid) != st["available"]:
                    self._log.info(f"{rid}: available={st['available']} health={st['health']}")
                    self._available[rid] = st["available"]


def _settle(item, deadline):
    if isinstance(item, Exception):
        return item
    while not item.done():
        if time.monotonic() >= deadline:
            item.cancel()
            return TimeoutError("no reply within the call timeout")
        time.sleep(0.005)
    try:
        reply = item.result()
    except Exception as exc:  # noqa: BLE001
        return exc
    try:
        data = json.loads(reply.result_json or "{}")
    except ValueError:
        return ValueError("reply is not JSON")
    if not reply.ok:
        return RuntimeError(data.get("error", "refused") if isinstance(data, dict) else "refused")
    return data if isinstance(data, dict) else ValueError("reply is not a JSON object")


def main(argv=None):
    import os
    import signal

    import rclpy
    from rclpy.signals import SignalHandlerOptions

    parser = argparse.ArgumentParser(prog="fleet_supervisor", description="HIVE /hive/fleet_control over instances.")
    parser.add_argument("--robot", action="append", required=True, help="an instance's robot id (repeat)")
    parser.add_argument("--profile", required=True, choices=sorted(report.EVIDENCE),
                        help="the fleet profile: its evidence class goes in the fleet report")
    parser.add_argument("--agent-commit", required=True, help="the agent repo commit the fleet runs")
    args = parser.parse_args(argv)
    try:
        fleet = report.fleet_block(args.profile, args.agent_commit)
    except ValueError as exc:
        print(f"fleet_supervisor: {exc}", file=sys.stderr)
        return 2
    if not os.environ.get("ROS_DOMAIN_ID", "").isdigit():
        print("fleet_supervisor: ROS_DOMAIN_ID must be set to the Hive domain", file=sys.stderr)
        return 2
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
    sup = Supervisor(args.robot, fleet=fleet)
    try:
        sup.start()
        while not stop.wait(0.2) and sup.spinning():
            pass
    finally:
        sup.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
