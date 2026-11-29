#!/usr/bin/env python3
"""The A11 laptop self-check probe (docs/PICKPLACE.md). A test harness: it reads emulator truth and starts emulator
faults through the control channel (scripts/emu_ctl.py), which no agent ever does. scripts/a11_checks.py judges
what it writes.

    a11_probe.py fault-on-close --car ID --camera ID [--duration S] [--timeout S] [--hz HZ] --out FILE
                                [--root DIR] [--domain N]
        watch the truth of --car until its gripper is seen commanded open and then commanded closed
        (gripper.target_open True, then False: the pick's close step), then start camera_blackout on --camera
        for --duration simulated seconds (default 30), so the camera is blind for the pick's verification and
        not before. A gripper already closed when the watch starts does not fire until it was seen open. The
        record (JSON): status fired | no_close | no_gripper | no_truth, the armed and close samples (simulated t,
        wall time, the gripper truth), and the fault (name, car, duration_s, wall time, the emulator's reply).
        --timeout: simulated seconds to watch (default 300).

Exit status: 0 the fault was started after the close, 1 it was not, 2 usage.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import emu_ctl  # noqa: E402
import fleet  # noqa: E402

FAULT = "camera_blackout"
DEFAULT_DURATION_S = 30.0
DEFAULT_TIMEOUT_S = 300.0
DEFAULT_HZ = 20.0  # the emulator's truth rate (hive_car_emulator control.TRUTH_HZ)
CONTROL_TIMEOUT_S = 5.0


class NoGripper(Exception):
    """The watched car has no gripper in the truth."""


def commanded_open(sample, car):
    """gripper.target_open of car in one truth sample (the last command, not the jaws' position); None when the
    car is not in the truth or has no gripper."""
    state = (sample.get("cars") or {}).get(car)
    gripper = state.get("gripper") if isinstance(state, dict) else None
    if not isinstance(gripper, dict) or not isinstance(gripper.get("target_open"), bool):
        return None
    return gripper["target_open"]


def first_close(samples, car):
    """(the first sample showing car's gripper commanded open, the first one after it commanded closed), reading
    the samples only up to that close; None when no such pair arrives. NoGripper when car has no gripper."""
    armed = None
    for sample in samples:
        target = commanded_open(sample, car)
        if target is None:
            raise NoGripper(f"{car} has no gripper in the emulator truth")
        if target:
            armed = sample if armed is None else armed
        elif armed is not None:
            return armed, sample
    return None


def _stamp(sample, car, wall):
    return {"t": sample["t"], "wall": wall, "gripper": sample["cars"][car]["gripper"]}


def fault_on_close(control, args):
    """The record of one fault-on-close watch through an open control client."""
    record = {"status": None, "car": args.car, "camera": args.camera, "fault_name": FAULT,
              "duration_s": args.duration, "started_wall": time.time(), "armed": None, "close": None, "fault": None}
    walls = {}

    def stamped():
        inner = control.stream(args.timeout, args.hz)
        try:
            for sample in inner:
                walls[id(sample)] = time.time()
                yield sample
        finally:
            inner.close()

    stream = stamped()
    try:
        found = first_close(stream, args.car)
    except NoGripper as exc:
        record.update(status="no_gripper", error=str(exc))
        return record
    except TimeoutError as exc:
        record.update(status="no_truth", error=str(exc))
        return record
    finally:
        stream.close()  # the truth stream ends before the fault request
    if found is None:
        record["status"] = "no_close"
        return record
    armed, close = found
    record["armed"], record["close"] = _stamp(armed, args.car, walls[id(armed)]), _stamp(close, args.car,
                                                                                          walls[id(close)])
    reply = control.call("fault", name=FAULT, car=args.camera, duration_s=args.duration)
    record["fault"] = {"name": FAULT, "car": args.camera, "duration_s": args.duration, "wall": time.time(),
                       "reply": reply}
    record["status"] = "fired"
    return record


def _positive(text):
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {text}")
    return value


def _parser():
    parser = argparse.ArgumentParser(prog="a11_probe.py", description="The A11 self-check probe (emulator truth "
                                     "and faults: test harness only, never for agents).")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fault-on-close", help="camera_blackout on --camera once --car's gripper is commanded closed")
    p.add_argument("--car", required=True, help="the car whose gripper close is watched")
    p.add_argument("--camera", required=True, help="the camera car blacked out")
    p.add_argument("--duration", type=_positive, default=DEFAULT_DURATION_S, help="simulated seconds of the fault")
    p.add_argument("--timeout", type=_positive, default=DEFAULT_TIMEOUT_S, help="simulated seconds to watch")
    p.add_argument("--hz", type=_positive, default=DEFAULT_HZ, help="truth samples per simulated second")
    p.add_argument("--out", required=True)
    p.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help="directory holding fleet.laptop.yaml")
    p.add_argument("--domain", type=int, help="control domain id (default: from fleet.laptop.yaml)")
    return parser


def main(argv=None, connect=None):
    args = _parser().parse_args(argv)
    client = emu_ctl._client_module()
    connect = client.EmulatorControl if connect is None else connect
    try:
        domain = emu_ctl.control_domain_id(args.root) if args.domain is None else args.domain
        with connect(domain, CONTROL_TIMEOUT_S) as control:
            record = fault_on_close(control, args)
    except (fleet.FleetError, TimeoutError, OSError, client.EmulatorControlError) as exc:
        record = {"status": "no_control", "error": f"{type(exc).__name__}: {exc}"}
    Path(args.out).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    line = {"fired": f"{FAULT} on {args.camera} at wall {(record.get('fault') or {}).get('wall')}, after the close of "
                     f"{args.car} at simulated t {(record.get('close') or {}).get('t')}"}
    print(f"a11_probe fault-on-close: {record['status']}: " + line.get(record["status"], record.get("error", "")),
          flush=True)
    return 0 if record["status"] == "fired" else 1


if __name__ == "__main__":
    sys.exit(main())
