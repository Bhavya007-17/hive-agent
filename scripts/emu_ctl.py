#!/usr/bin/env python3
"""emu_ctl: the emulator's control channel from the command line. For test scripts and humans, never agents.

    emu_ctl.py ping | truth | reset | clear-faults
    emu_ctl.py watch --seconds S [--hz N]
    emu_ctl.py add-obstacle '<json>'      emu_ctl.py remove-obstacle <id>
    emu_ctl.py place-block '<json>'       emu_ctl.py remove-block <id>
    emu_ctl.py set-pose <car> <x> <y> <yaw>
    emu_ctl.py fault <name> [--car C] [--duration S] [--outbound] [--twist LINEAR_X ANGULAR_Z]

Everything it prints is emulator truth (true poses, world state): evidence for test scripts, never an input
of an agent. The control domain is `emulator_control_domain_id` of fleet.laptop.yaml (through
scripts/fleet.py). The caller sets the ROS environment: source scripts/ros_local_env.sh.

Results are printed as one JSON line; `watch` prints one compact line per truth sample (simulated time,
then per car x y yaw v_left v_right left_pwm/right_pwm blocked).

Common options (before the command): --root DIR, --domain N (override the control domain), --timeout S.
Exit status: 0 ok, 1 refused by the emulator or no emulator answering, 2 usage error.
"""
import argparse
import json
import sys
from pathlib import Path

import fleet

DEFAULT_TIMEOUT_S = 5.0
DEFAULT_WATCH_HZ = 10.0
PLAIN_OPS = {"ping": "ping", "truth": "truth", "reset": "reset", "clear-faults": "clear_faults"}


class UsageError(Exception):
    """A command line that cannot become a request."""


def control_domain_id(root):
    """The emulator control domain of the laptop fleet file. Raises fleet.FleetError."""
    data = fleet.load_fleet(Path(root) / "fleet.laptop.yaml")
    fleet.emulated_cars(data)  # refuses a fleet file that does not validate
    return data["emulator_control_domain_id"]


def _json_object(text, what):
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise UsageError(f"{what}: the argument is not valid JSON ({exc})") from exc
    if not isinstance(value, dict):
        raise UsageError(f"{what}: the argument must be a JSON object, got {type(value).__name__}")
    return value


def _fault_arguments(args):
    optional = {
        "car": args.car,
        "duration_s": args.duration,
        "outbound": True if args.outbound else None,
        "twist": None if args.twist is None else {"linear_x": args.twist[0], "angular_z": args.twist[1]},
    }
    return {"name": args.name, **{key: value for key, value in optional.items() if value is not None}}


def request(args):
    """(op, arguments) of COMMON2 contract 4 for a parsed command line (not for `watch`). Raises UsageError."""
    command = args.command
    if command in PLAIN_OPS:
        return PLAIN_OPS[command], {}
    if command == "add-obstacle":
        return "add_obstacle", {"obstacle": _json_object(args.json, "add-obstacle")}
    if command == "remove-obstacle":
        return "remove_obstacle", {"obstacle_id": args.id}
    if command == "place-block":
        return "place_block", {"block": _json_object(args.json, "place-block")}
    if command == "remove-block":
        return "remove_block", {"block_id": args.id}
    if command == "set-pose":
        return "set_pose", {"car": args.car, "x": args.x, "y": args.y, "yaw": args.yaw}
    if command == "fault":
        return "fault", _fault_arguments(args)
    raise UsageError(f"no request for command {command!r}")


def watch_line(sample):
    """One compact line for one truth sample."""
    cars = []
    for car, state in sample["cars"].items():
        command = state["wheel_cmd"]
        cars.append(f"{car} x={state['x']:.4f} y={state['y']:.4f} yaw={state['yaw']:+.4f} "
                    f"vl={state['v_left']:+.3f} vr={state['v_right']:+.3f} "
                    f"pwm={command['left_pwm']}/{command['right_pwm']} blocked={int(state['blocked'])}")
    return " | ".join([f"emulated truth t={sample['t']:.2f}"] + cars)


def _parser():
    parser = argparse.ArgumentParser(prog="emu_ctl.py", description="The emulator control channel (emulator "
                                     "truth: for test scripts and humans, never for agents).")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help="directory holding fleet.laptop.yaml")
    parser.add_argument("--domain", type=int, help="control domain id (default: from fleet.laptop.yaml)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="seconds to wait for a reply")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in PLAIN_OPS:
        sub.add_parser(name)
    watch = sub.add_parser("watch", help="print truth samples for S simulated seconds")
    watch.add_argument("--seconds", type=float, required=True)
    watch.add_argument("--hz", type=float, default=DEFAULT_WATCH_HZ)
    for name, what in (("add-obstacle", "arena obstacle"), ("place-block", "arena block")):
        sub.add_parser(name).add_argument("json", help=f"the {what} as a JSON object")
    for name in ("remove-obstacle", "remove-block"):
        sub.add_parser(name).add_argument("id")
    pose = sub.add_parser("set-pose")
    pose.add_argument("car")
    for name in ("x", "y", "yaw"):
        pose.add_argument(name, type=float)
    fault = sub.add_parser("fault")
    fault.add_argument("name")
    fault.add_argument("--car")
    fault.add_argument("--duration", type=float, metavar="S", help="simulated seconds")
    fault.add_argument("--outbound", action="store_true", help="link_drop: the car's sensor topics go silent too")
    fault.add_argument("--twist", type=float, nargs=2, metavar=("LINEAR_X", "ANGULAR_Z"),
                       help="manual_publisher: publish this Twist once")
    return parser


def _client_module():
    """hive_car_emulator.control_client from this checkout (imports without ROS; a client needs rclpy)."""
    package_root = str(fleet.DEFAULT_ROOT / "hive_car_emulator")
    if package_root not in sys.path:
        sys.path.insert(0, package_root)
    from hive_car_emulator import control_client

    return control_client


def main(argv=None, connect=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        op, arguments = (None, None) if args.command == "watch" else request(args)
    except UsageError as exc:
        parser.error(str(exc))
    client = _client_module()
    connect = client.EmulatorControl if connect is None else connect
    try:
        domain = control_domain_id(args.root) if args.domain is None else args.domain
        with connect(domain, args.timeout) as control:
            if args.command == "watch":
                for sample in control.stream(args.seconds, args.hz):  # each line as its sample arrives
                    print(watch_line(sample), flush=True)
            else:
                print(json.dumps(control.call(op, **arguments), sort_keys=True))
    except (fleet.FleetError, TimeoutError, client.EmulatorControlError) as exc:
        print(f"emu_ctl.py: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"emu_ctl.py: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
