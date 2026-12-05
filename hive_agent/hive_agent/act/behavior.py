"""B3: the instance's way to the behaviour node, only through the car's AgenticROS server (act/agenticros.py).

    start(car, kind, value)  ros2_service_call /hive/behavior/start (hive_interfaces/srv/FleetControl): command
                             "turn" args {"deg": value} | "drive" args {"m": value} | B4: "approach" args value =
                             {"stop_m": m, "query": text} -> the accepted state, or BehaviorRefused(code, error)
                             with the node's refusal
    state(car)               ros2_subscribe_once /hive/behavior/state (std_msgs/msg/String JSON)
    cancel(car)              ros2_service_call /hive/behavior/cancel
    run(car, kind, value)    start, then read the state until that behaviour has ended; its final entry

The service names and types are exactly SERVICES, the client's service allowlist for a body with the behavior
primitive (hive_agent.core.instance.service_allowlist): anything else is refused before the server.
"""
from __future__ import annotations

import asyncio
import json
import time

START = "/hive/behavior/start"
CANCEL = "/hive/behavior/cancel"
STATE = "/hive/behavior/state"
SERVICE_TYPE = "hive_interfaces/srv/FleetControl"
STATE_TYPE = "std_msgs/msg/String"
SERVICES = {START: SERVICE_TYPE, CANCEL: SERVICE_TYPE}
ARG = {"turn": "deg", "drive": "m", "approach": None}   # B4: approach takes its args object {stop_m, query} as is
ENDED = ("succeeded", "failed", "cancelled", "stopped", "unverified")


class BehaviorRefused(RuntimeError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


def _response(result):
    """(ok, body) of a FleetControl answer as the server returns it (response: {ok, result_json})."""
    resp = result.response if isinstance(result.response, dict) else {}
    try:
        body = json.loads(resp.get("result_json") or "{}")
    except ValueError:
        body = {"error": f"unparsable result_json {resp.get('result_json')!r}"}
    return bool(result.success) and bool(resp.get("ok")), body


async def start(car, kind, value, extra=None):
    """extra: more args for the node (a turn back: {"blind_ok": true})."""
    if kind not in ARG:
        raise ValueError(f"kind must be one of {sorted(ARG)}, got {kind!r}")
    args = value if ARG[kind] is None else {ARG[kind]: value}
    if not isinstance(args, dict):
        raise ValueError(f"{kind} takes an args object, got {value!r}")
    args = {**args, **(extra or {})}
    result = await car.service(START, SERVICE_TYPE, {"command": kind, "args_json": json.dumps(args)})
    ok, body = _response(result)
    if not ok:
        raise BehaviorRefused(body.get("code", "refused"), body.get("error", f"service answered {result!r}"))
    return body


async def state(car, timeout_ms=3000):
    read = await car.read(STATE, STATE_TYPE, timeout_ms)
    message = read.message if isinstance(read.message, dict) else {}
    return json.loads(message.get("data") or "{}")


async def cancel(car):
    result = await car.service(CANCEL, SERVICE_TYPE, {"command": "cancel", "args_json": ""})
    return _response(result)[1]


async def run(car, kind, value, *, timeout_s, poll_s=0.2, on_state=None, extra=None):
    """Start one behaviour and wait for its end: its final state entry (the node's `last` with that id, or the
    current entry once it ended). Cancels it and raises TimeoutError after timeout_s."""
    accepted = await start(car, kind, value, extra)
    ident = accepted["id"]
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        doc = await state(car)
        if on_state is not None:
            on_state(doc)
        for entry in (doc.get("behavior"), doc.get("last")):
            if isinstance(entry, dict) and entry.get("id") == ident and entry.get("status") in ENDED:
                return entry
        await asyncio.sleep(poll_s)
    await cancel(car)
    raise TimeoutError(f"behaviour {ident} ({kind} {value}) did not end within {timeout_s:g} s; cancelled")
