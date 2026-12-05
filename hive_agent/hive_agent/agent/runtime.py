"""The agent's tools on a camera robot (B4), only through the car's AgenticROS server (the instance's client):

    refresh()                    ros2_subscribe_once /hive/perception/state, /hive/behavior/state, /hive/vo/odom
    look(query)                  ros2_service_call /hive/perception/detect (a new frame), then refresh and, when the
                                 perception state names a scene_model, /hive/perception/describe of that frame: the
                                 look's scene, a vision model's words (a hint, never a measurement) or why it has none
    scan(step_deg, query)        looks and closed-loop turns (act/behavior.py) through a full circle; stops facing
                                 the object once a detection passes the query
    turn(deg) / drive(m)         act/behavior.run turn / drive (the behaviour node: VO closed loop, depth bumper)
    explore(heading_deg, max_m)  turn to the heading, refresh, drive what depth leaves room for (up to max_m)
    approach(id, stop_m, query)  /hive/perception/track start id, act/behavior.run approach {stop_m, query}, track stop
    stop()                       /hive/behavior/cancel, then ros2_estop (zero on the cmd guard's input)
    stationary_frame()           the robot still (no behaviour running, the guard idle) and a perception frame
                                 stamp taken after that, for the verifier
    detect(query)                one detect answer

Every move streams through the cmd guard (the behaviour node writes only its nav input; rule 5). Poses are the
odometry's (rtabmap rgbd_odometry: its frame is the optical frame of its first image), put on the floor with the
self-measured camera pitch and roll (hive_agent.calib.frames). Nothing here decides: the loop and the verifier do.
"""
from __future__ import annotations

import asyncio
import json
import math
import time

import numpy as np

from hive_agent.act import behavior as behavior_port
from hive_agent.calib import frames

from .world import Pose, Snapshot

PERCEPTION_STATE = "/hive/perception/state"
DETECT, TRACK, DESCRIBE = "/hive/perception/detect", "/hive/perception/track", "/hive/perception/describe"
VO_ODOM = "/hive/vo/odom"
GUARD_STATE = "/hive/guard_state"
STRING, ODOMETRY, FLEET_CONTROL = "std_msgs/msg/String", "nav_msgs/msg/Odometry", "hive_interfaces/srv/FleetControl"
SERVICES = {DETECT: FLEET_CONTROL, TRACK: FLEET_CONTROL,   # the perception node's (the client's allowlist, B4)
            DESCRIBE: FLEET_CONTROL}                        # the look's scene description
LOST_COVARIANCE = 9999.0
READ_MS = 2000
STILL_WAIT_S = 3.0
TRACK_WAIT_S = 2.0   # ten perception states at 5 Hz for a started track to show (transport bound)
POLL_S = 0.1
ESTOP_WAIT_S = 2.0   # twice the cmd guard's estop latch (latch_s 1 s, guard params)
TIMEOUT_MARGIN_S = 5.0


def floor_pose(odom: dict, up) -> Pose | None:
    """The robot's pose on the floor in the odometry frame from a nav_msgs/Odometry message as rosbridge gives it;
    None when the odometry is lost (covariance >= 9999 or a zero quaternion)."""
    try:
        pose = odom["pose"]["pose"]
        q, p = pose["orientation"], pose["position"]
        cov = odom["pose"].get("covariance") or [0.0]
    except (KeyError, TypeError):
        return None
    if cov and cov[0] >= LOST_COVARIANCE or all(abs(q.get(k, 0.0)) < 1e-12 for k in ("x", "y", "z", "w")):
        return None
    rot = frames.quat_to_rot(q["x"], q["y"], q["z"], q["w"])
    fwd, left = frames.floor_axes(up)
    pos = np.array([p["x"], p["y"], p["z"]], dtype=float)
    heading = rot @ fwd
    return Pose(float(pos @ fwd), float(pos @ left), math.atan2(float(heading @ left), float(heading @ fwd)))


def _fc_body(result):
    """(ok, body) of a FleetControl answer through ros2_service_call."""
    return behavior_port._response(result)


class CarRuntime:
    last_turn = None   # {deg: what the last turn turned (achieved, else asked), back: it was a turn back}

    def __init__(self, car, cfg, limits, *, clock=time.monotonic, wall=time.time, log=None, on_move=None):
        self.car, self.cfg, self.limits, self.clock, self.wall = car, cfg, limits, clock, wall
        self.log = log or (lambda kind, **fields: None)
        self.on_move = on_move or (lambda: None)   # before any behaviour starts (the attempt's possible effect)
        cam = cfg["self"]["camera"]
        self.up = frames.up_from_pitch_roll(cam["pitch_down_deg"], cam["roll_deg"])
        self.last = None
        self.track_on = False

    # ----------------------------------------------------------------------------------------------- reading
    async def _read_json(self, topic):
        read = await self.car.read(topic, STRING, READ_MS)
        if read.truncated or not isinstance(read.message, dict):
            raise ValueError(f"{topic}: the read came back truncated")
        return json.loads(read.message.get("data") or "{}")

    async def refresh(self) -> Snapshot:
        problems = []

        async def get(coro, what):
            try:
                return await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - an unread sensor is a problem the loop and safety see
                problems.append(f"{what}: {type(exc).__name__}: {str(exc)[:120]}")
                return None
        perception, behavior, odom = await asyncio.gather(
            get(self._read_json(PERCEPTION_STATE), "perception state"),
            get(self._read_json(behavior_port.STATE), "behaviour state"),
            get(self.car.read(VO_ODOM, ODOMETRY, READ_MS), "odometry"))
        now_wall = self.wall()
        age = None
        if isinstance(perception, dict) and isinstance(perception.get("stamp"), (int, float)):
            age = round(max(0.0, now_wall - perception["stamp"]), 3)
        pose = None
        if odom is not None and not odom.truncated and isinstance(odom.message, dict):
            pose = floor_pose(odom.message, self.up)
        vo = (behavior or {}).get("vo") or {}
        vo_ok = bool(vo.get("ok")) and pose is not None
        snap = Snapshot(self.clock(), perception, age, behavior, pose, vo_ok, (behavior or {}).get("guard_mode"),
                        tuple(problems))
        self.last = snap
        return snap

    # ------------------------------------------------------------------------------------------------ perceive
    async def detect(self, query):
        result = await self.car.service(DETECT, FLEET_CONTROL, {"command": "detect",
                                                                "args_json": json.dumps({"query": query})})
        ok, body = _fc_body(result)
        if not ok:
            raise RuntimeError(f"detect {query!r} refused: {body.get('error', body)}"[:300])
        return body

    async def describe(self, query, id_prefix=None):
        """One hive.perception-describe.v1 answer: a vision model's words about the colour frame of detect answer
        id_prefix, else the newest frame. RuntimeError when the node refuses the request."""
        args = {key: value for key, value in (("query", query), ("id_prefix", id_prefix)) if value}
        result = await self.car.service(DESCRIBE, FLEET_CONTROL, {"command": "describe",
                                                                  "args_json": json.dumps(args)})
        ok, body = _fc_body(result)
        if not ok:
            raise RuntimeError(f"describe refused: {body.get('error', body)}"[:300])
        return body

    async def _scene(self, query, id_prefix):
        """The look's scene: {model, frame_stamp, text, latency_ms} or, without a description, {absent: why} (and the
        model and frame when known). Asked only when the latest perception state names a scene_model; a failure is
        the absence's reason, never the look's."""
        model = ((self.last.perception or {}) if self.last is not None else {}).get("scene_model")
        if not model:
            return {"absent": "the perception node runs no vision model"}
        try:
            body = await self.describe(query, id_prefix)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the look goes on without its hint
            return {"model": model, "absent": f"{type(exc).__name__}: {exc}"[:200]}
        model = body.get("model") or model
        if not body.get("text"):
            return {"model": model, "frame_stamp": body.get("frame_stamp"),
                    "absent": str(body.get("error") or "the model gave no text")[:200]}
        return {"model": model, "frame_stamp": body.get("frame_stamp"), "text": body["text"],
                "latency_ms": body.get("latency_ms")}

    @staticmethod
    def _dets(body):
        out = []
        for d in body.get("detections", []):
            out.append({**d, "passes": True})
        for d in body.get("rejected", []):
            out.append({**d, "passes": False})
        return out

    @staticmethod
    def _show(d):
        return {"id": d["id"], "label": d.get("label"), "passes": d["passes"], "bearing_deg": d.get("bearing_deg"),
                "range_m": d.get("range_m"), "colour": (d.get("colour") or {}).get("name"),
                **({"why_not": d["rejected"]} if d.get("rejected") else {})}

    async def look(self, query):
        out = {}
        raw = []
        prefix = None
        if query:
            try:
                body = await self.detect(query)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to the loop as the look's result
                out["detect_error"] = str(exc)[:300]
            else:
                raw = self._dets(body)
                prefix = body.get("id_prefix")
                out.update(frame_stamp=body.get("frame_stamp"), image=body.get("image"),
                           detector=body.get("backend"), emulated=body.get("emulated"))
        snap, scene = await asyncio.gather(self.refresh(), self._scene(query, prefix))
        from .loop import free_summary
        out.update(detections=[self._show(d) for d in raw], free_space=free_summary(snap, self.limits),
                   pose=snap.pose, detections_raw=raw, scene=scene)
        return out

    # --------------------------------------------------------------------------------------------------- moves
    def _pulses(self, expected):
        """How many pulses of behavior.pulse_s a move of expected seconds takes (0: continuous); each rests up to
        calibration.settle_max_s (behavior_core)."""
        pulse_s = self.cfg["policy"].get("behavior.pulse_s")
        return math.ceil(expected / pulse_s) if pulse_s else 0

    def _timeout(self, kind, value):
        """A behaviour's wait: its own timeout (behavior.timeout_factor x (expected + settle) + the corrections' and
        the pulses' settles, as behavior_core computes it) plus a margin for the transport."""
        slf, pol = self.cfg["self"], self.cfg["policy"]
        rate = slf["cruise"]["w_achieved_radps"] if kind == "turn" else slf["cruise"]["v_achieved_mps"]
        goal = math.radians(abs(value)) if kind == "turn" else abs(value)
        expected = goal / max(rate, 1e-6)
        return pol["behavior.timeout_factor"] * (expected + pol["calibration.settle_max_s"]) \
            + (pol["behavior.max_corrections"] + self._pulses(expected)) * pol["calibration.settle_max_s"] \
            + TIMEOUT_MARGIN_S

    def _approach_timeout(self, rng, stop_m):
        """The approach's wait: its own timeout as behavior_core.start_approach computes it (the drive to stop_m and a
        half turn at the measured rates, the corrections', redetects' and pulses' settles) plus the transport margin."""
        slf, pol = self.cfg["self"], self.cfg["policy"]
        expected = max(rng - stop_m, 0.0) / max(slf["cruise"]["v_achieved_mps"], 1e-6) \
            + math.pi / max(slf["cruise"]["w_achieved_radps"], 1e-6)
        settles = pol["behavior.max_corrections"] * 2 + 2 + self._pulses(expected)
        return pol["behavior.timeout_factor"] * (expected + pol["calibration.settle_max_s"]) \
            + settles * pol["calibration.settle_max_s"] + TIMEOUT_MARGIN_S

    async def _estop_cleared(self):
        """The cmd guard latches an estop for its latch_s (1 s): the skill's start sends one (skills/base.py), so does
        stop(), and a behaviour started inside the latch is refused guard_estop (B4 laptop gate run 7, c). While the
        latest reading says estop, wait for it to clear, at most ESTOP_WAIT_S; the behaviour node judges after that."""
        if self.last is None or self.last.guard_mode != "estop":
            return
        end = self.clock() + ESTOP_WAIT_S
        while self.clock() < end:
            await asyncio.sleep(POLL_S)
            if (await self.refresh()).guard_mode != "estop":
                return

    async def _behave(self, kind, value, timeout_s, extra=None):
        self.on_move()
        await self._estop_cleared()
        try:
            final = await (behavior_port.run(self.car, kind, value, timeout_s=timeout_s, extra=extra) if extra else
                           behavior_port.run(self.car, kind, value, timeout_s=timeout_s))
        except behavior_port.BehaviorRefused as exc:
            return {"status": "refused", "reason": f"{exc.code}: {exc}"[:300], "code": exc.code}
        except TimeoutError as exc:
            return {"status": "failed", "reason": str(exc)[:300], "code": "timeout"}
        except asyncio.CancelledError:
            await asyncio.shield(self._cancel_quietly())
            raise
        return {k: final.get(k) for k in ("status", "reason", "mode", "achieved", "corrections", "bumper",
                                          "elapsed_s", "range_m", "bearing_deg", "redetects")
                if final.get(k) is not None or k in ("status", "achieved")}

    async def _cancel_quietly(self):
        try:
            await behavior_port.cancel(self.car)
        except Exception:  # noqa: BLE001
            pass

    async def turn(self, deg, back=False):
        """back: the turn back the way the robot came (safety.turn_back_deg), which the behaviour runs blind."""
        timeout = self._timeout("turn", deg)
        out = await (self._behave("turn", deg, timeout, extra={"blind_ok": True}) if back else
                     self._behave("turn", deg, timeout))
        if out.get("status") != "refused":
            done = out.get("achieved")
            self.last_turn = {"deg": float(done) if isinstance(done, (int, float)) else float(deg), "back": back}
        return out

    async def drive(self, m, escape=False):
        """escape: a reverse away from a wall that fills the view, which the behaviour runs open loop."""
        if escape:
            return await self._behave("drive", m, self._timeout("drive", m), extra={"blind_ok": True})
        return await self._behave("drive", m, self._timeout("drive", m))

    async def scan(self, step_deg, query):
        n = max(1, int(round(360.0 / step_deg)))
        step = 360.0 / n
        entries, found, reason = [], None, None
        for i in range(n):
            look = await self.look(query)
            snap = self.last
            passing = [d["id"] for d in look["detections"] if d["passes"]]
            entries.append({"pose": look.get("pose"), "clear_m": snap.clear_ahead(self.limits.basis) if snap else None,
                            "sectors": ((snap.free() or {}).get("sectors") if snap else None),
                            "detections_raw": look.get("detections_raw", []),
                            "heading_deg": None if look.get("pose") is None else
                            round(math.degrees(look["pose"].yaw), 1), "passing": passing,
                            "detect_error": look.get("detect_error"), "scene": look.get("scene")})
            if passing:
                found = passing[0]
                break
            if i < n - 1:
                turned = await self.turn(step)
                if turned.get("status") != "succeeded":
                    reason = f"turn {i + 1} of {n - 1} ended {turned.get('status')}: {turned.get('reason')}"
                    break
        shown = [{"heading_deg": e["heading_deg"], "clear_m": e["clear_m"], "passing": e["passing"],
                  **({"detect_error": e["detect_error"]} if e["detect_error"] else {})} for e in entries]
        last_dets = [self._show(d) for d in entries[-1]["detections_raw"]] if entries else []
        scenes = [{"heading_deg": e["heading_deg"], **e["scene"]} for e in entries if e.get("scene")]
        return {"status": "found" if found else ("stopped" if reason else "complete"), "step_deg": round(step, 2),
                "looks": len(entries), "headings": shown, "found": found, "detections_now": last_dets,
                **({"reason": reason} if reason else {}), "scenes": scenes, "entries": entries}

    async def explore(self, heading_deg, max_m):
        snap = self.last if self.last is not None else await self.refresh()
        if snap.pose is None:
            return {"status": "failed", "reason": "no odometry pose"}
        delta = (heading_deg - math.degrees(snap.pose.yaw) + 180.0) % 360.0 - 180.0
        out = {"heading_deg": heading_deg}
        if abs(delta) >= self.limits.turn_tol_deg:
            turned = await self.turn(round(delta, 2))
            out["turn"] = turned
            if turned.get("status") != "succeeded":
                return {**out, "status": "failed", "reason": f"the turn ended {turned.get('status')}"}
        snap = await self.refresh()
        clear = snap.clear_ahead(self.limits.basis)
        room = self.limits.explore_room(clear)   # it stops agent.turn_room_m short: the robot can turn there
        out.update(clear_m=clear, room_m=round(room, 3))
        if snap.perception is None or snap.perception_age_s is None or \
                snap.perception_age_s > self.limits.perception_stale_s:
            return {**out, "status": "blocked", "reason": "no fresh perception state after the turn"}
        dist = round(min(max_m, room), 3)
        if dist < self.limits.min_drive_m:
            return {**out, "status": "blocked", "reason": f"depth leaves {room:.2f} m to drive ahead (it stops "
                                                          f"agent.turn_room_m {self.limits.turn_room_m:g} m short)"}
        driven = await self.drive(dist)
        return {**out, "drive": driven, "status": driven.get("status")}

    async def approach(self, detection_id, stop_m, query, det=None):
        try:
            result = await self.car.service(TRACK, FLEET_CONTROL, {"command": "start",
                                                                   "args_json": json.dumps({"id": detection_id})})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            return {"status": "failed", "reason": f"track start: {type(exc).__name__}: {exc}"[:300]}
        ok, body = _fc_body(result)
        if not ok:
            return {"status": "failed", "reason": f"track start refused: {body.get('error', body)}"[:300]}
        self.track_on = True
        rng = (det or {}).get("range_m") or self.limits.stop_m_max
        try:
            end = self.clock() + TRACK_WAIT_S
            while True:   # the behaviour node needs the track in a perception state before it accepts the approach
                snap = await self.refresh()
                track = (snap.perception or {}).get("track") or {}
                if track.get("id") == detection_id and track.get("state") == "tracking" and \
                        track.get("bearing_deg") is not None:
                    break
                if self.clock() >= end:
                    return {"status": "failed", "reason": f"the track on {detection_id} did not reach the perception "
                                                          f"state within {TRACK_WAIT_S:g} s: {track or 'no track'}"[:300]}
                await asyncio.sleep(POLL_S)
            return await self._behave("approach", {"stop_m": stop_m, "query": query},
                                      self._approach_timeout(rng, stop_m))
        finally:
            await asyncio.shield(self._track_stop())

    async def _track_stop(self):
        if not self.track_on:
            return
        self.track_on = False
        try:
            await self.car.service(TRACK, FLEET_CONTROL, {"command": "stop", "args_json": ""})
        except Exception:  # noqa: BLE001 - a track left running only costs perception time
            pass

    async def stop(self):
        out = {}
        try:
            out["behavior"] = await behavior_port.cancel(self.car)
        except Exception as exc:  # noqa: BLE001
            out["behavior_error"] = f"{type(exc).__name__}: {exc}"[:200]
        try:
            await self.car.estop()
            out["estop"] = "sent"
        except Exception as exc:  # noqa: BLE001
            out["estop_error"] = f"{type(exc).__name__}: {exc}"[:200]
        return out

    # ------------------------------------------------------------------------------------------- the verifier's
    async def stationary_frame(self):
        """(frame stamp after the robot was seen still, None) or (None, why): no behaviour running and the guard idle
        (or estop: wheels held at zero) within STILL_WAIT_S, then calibration.rest_s plus the coast, then the newest
        perception state's frame stamp."""
        end = self.clock() + STILL_WAIT_S
        why = "no reading"
        while True:
            snap = await self.refresh()
            mode = snap.guard_mode
            if not snap.behavior_running and mode in ("idle", "estop"):
                break
            why = "a behaviour is running" if snap.behavior_running else f"the cmd guard is in {mode}"
            if self.clock() >= end:
                return None, f"not stationary after {STILL_WAIT_S:g} s: {why}"
            await asyncio.sleep(POLL_S)
        slf, pol = self.cfg["self"], self.cfg["policy"]
        await asyncio.sleep(pol["calibration.rest_s"] + slf["response"]["v_coast_s"])
        snap = await self.refresh()
        wait_end = self.clock() + self.limits.perception_stale_s
        while snap.frame_stamp is None and self.clock() < wait_end:   # B4 gate runs 15, 17: none read just then
            await asyncio.sleep(POLL_S)
            snap = await self.refresh()
        if snap.behavior_running or snap.guard_mode not in ("idle", "estop"):
            return None, "it moved again while settling"
        if snap.frame_stamp is None:
            return None, "no perception frame"
        return snap.frame_stamp, None
