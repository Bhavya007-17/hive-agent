"""B4 test fakes: a 2D world (walls, objects), a SimRuntime that is the real agent.runtime.CarRuntime with only its
sensor and actuator primitives simulated (refresh, detect, the behaviours, the track service), a scripted model, and
Limits from the repo's real arena/policy.yaml."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

from hive_agent.agent import safety, tools
from hive_agent.agent.runtime import TRACK, CarRuntime
from hive_agent.agent.world import Pose, Snapshot, wrap_deg
from hive_agent.llm.client import ToolCall
from hive_agent.policy import load_policy, policy_path

ROOT = Path(__file__).resolve().parents[2]
HFOV = 69.0
SEE_M = 3.0      # the sim's detector and depth reach
CORRIDOR_HALF_M = 0.12   # the sim's approach stops on a wall this close to its line (the emulator's corridor bumper)

CFG = {"calibrated": True, "due": None, "caps": {"v_max_mps": 0.3, "w_max_radps": 2.0}, "camera": {"rate_hz": 5.0},
       "bumper": {"margin_m": 0.15, "basis": "view", "width_m": None, "front_offset_m": None,
                  "reference": "from_camera"},
       "policy": {"behavior.timeout_factor": 3.0, "behavior.max_corrections": 2, "calibration.settle_max_s": 3.0,
                  "calibration.rest_s": 0.0},
       "self": {"floor": {"v_mps": 0.13, "w_radps": 1.2, "wheel_mps": 0.13},
                "response": {"v_sign": 1, "w_sign": 1, "v_coast_s": 0.40, "w_coast_s": 0.40},
                "cruise": {"v_mps": 0.186, "w_radps": 1.464, "v_achieved_mps": 0.12, "w_achieved_radps": 0.7},
                "camera": {"height_m": 0.12, "pitch_down_deg": 12.0, "roll_deg": 0.0, "mount_x_m": None}}}


# The values the B4 loop scenarios (walls, corners, the gate's divider) were built on. The live policy is the
# user's call and changed at the real camera car on 2026-12-05 (2 cm margins, a turn needs 2 cm): the scenarios keep
# testing the loop's logic at these values, the live values are checked where they are named (test_policy, test_b3).
SCENARIO_POLICY = {"agent.turn_room_m": 0.30, "depth_bumper.margin_m": 0.05, "behavior.margin_m": 0.10}


class _Pinned:
    """The repo's policy with SCENARIO_POLICY's values in place of its own."""

    def __init__(self, pol, pins):
        self._pol, self._pins = pol, pins

    def value(self, key):
        return self._pins[key] if key in self._pins else self._pol.value(key)

    def __contains__(self, key):
        return key in self._pol

    def __getattr__(self, name):
        return getattr(self._pol, name)


def policy():
    return _Pinned(load_policy(policy_path(ROOT)), SCENARIO_POLICY)


def limits(**over):
    lim = safety.limits_of(CFG, policy(), HFOV)
    return safety.Limits(**{**{k: getattr(lim, k) for k in lim.__dataclass_fields__}, **over})


def tool_list(lim=None, mode=tools.FIND):
    return tools.build({"camera", "depth", "drive"}, ("behavior",), lim or limits(), mode)


def perception_doc(clear_m, stamp=1000.0, frame_stamp=1.0, sectors=None, error=None, track=None):
    if sectors is None:
        sectors = [{"bearing_deg": b, "nearest_m": clear_m, "floor_seen_m": clear_m} for b in range(-30, 31, 5)]
    return {"schema": "hive.perception-state.v1", "stamp": stamp, "frame_stamp": frame_stamp, "error": error,
            "floor": {"ok": True}, "free": {"sector_deg": 5, "sectors": sectors, "corridor": None,
                                            "view": {"clear_m": clear_m}}, "track": track}


def snapshot(clear_m=2.0, pose=Pose(0.0, 0.0, 0.0), age=0.1, vo_ok=True, running=False, **kw):
    behavior = {"behavior": {"status": "running"} if running else None}
    return Snapshot(0.0, perception_doc(clear_m, **kw), age, behavior, pose, vo_ok, "idle")


class ScriptedModel:
    """A model that answers each turn with the next scripted (name, args); (None, why) is an invalid reply."""

    configured = True

    def __init__(self, *calls):
        self.calls = list(calls)
        self.turns = []

    def call_tools(self, messages, tool_defs, attempts=2):
        self.turns.append({"messages": messages, "tools": [t["name"] for t in tool_defs]})
        name, args = self.calls.pop(0)
        if name is None:
            return ToolCall(None, None, "invalid", attempts, "scripted", "sha", 1.0, {}, (str(args),) * attempts)
        return ToolCall(name, args, "llm", 1, "scripted", "sha", 1.0, {"total_tokens": 10}, ())


# ------------------------------------------------------------------ the 2D world


def _ray_rect(px, py, dx, dy, rect):
    """Distance along the unit ray to an axis-aligned rectangle (x0, y0, x1, y1), None when missed."""
    x0, y0, x1, y1 = rect
    tmin, tmax = -math.inf, math.inf
    for p, d, lo, hi in ((px, dx, x0, x1), (py, dy, y0, y1)):
        if abs(d) < 1e-12:
            if p < lo or p > hi:
                return None
            continue
        a, b = (lo - p) / d, (hi - p) / d
        tmin, tmax = max(tmin, min(a, b)), min(tmax, max(a, b))
    if tmax < max(tmin, 0.0):
        return None
    return max(tmin, 0.0)


def _ray_out(px, py, dx, dy, bounds):
    x0, y0, x1, y1 = bounds
    ts = []
    if dx > 1e-12:
        ts.append((x1 - px) / dx)
    if dx < -1e-12:
        ts.append((x0 - px) / dx)
    if dy > 1e-12:
        ts.append((y1 - py) / dy)
    if dy < -1e-12:
        ts.append((y0 - py) / dy)
    return min(ts) if ts else math.inf


class Sim:
    """Robot pose (VO frame), arena bounds, walls, objects {label, colour, xy}. Moves are exact."""

    def __init__(self, bounds, walls=(), objects=(), pose=(0.0, 0.0, 0.0)):
        self.bounds, self.walls, self.objects = bounds, list(walls), list(objects)
        self.x, self.y, self.yaw = pose
        self.t = 0.0
        self.n = 0
        self.track = None   # (detection id, object index)
        self.answers = {}   # detection id -> object index (the node's last answers)

    def tick(self):
        self.t += 0.2
        return round(self.t, 3)

    def ray(self, deg, objects=True):
        a = self.yaw + math.radians(deg)
        dx, dy = math.cos(a), math.sin(a)
        d = _ray_out(self.x, self.y, dx, dy, self.bounds)
        for w in self.walls:
            t = _ray_rect(self.x, self.y, dx, dy, w)
            if t is not None:
                d = min(d, t)
        if objects:
            for o in self.objects:
                ox, oy = o["xy"]
                t = _ray_rect(self.x, self.y, dx, dy, (ox - 0.05, oy - 0.05, ox + 0.05, oy + 0.05))
                if t is not None:
                    d = min(d, t)
        return d

    def rel(self, i):
        ox, oy = self.objects[i]["xy"]
        rng = math.hypot(ox - self.x, oy - self.y)
        brg = wrap_deg(math.degrees(math.atan2(oy - self.y, ox - self.x) - self.yaw))
        return rng, brg

    def visible(self, i):
        rng, brg = self.rel(i)
        if abs(brg) > HFOV / 2 or rng > SEE_M:
            return False
        return self.ray(brg, objects=False) >= rng - 0.06

    def free(self):
        sectors = []
        for b in range(-30, 31, 5):
            d = self.ray(b)
            sectors.append({"bearing_deg": float(b), "nearest_m": round(d, 3) if d <= SEE_M else None,
                            "floor_seen_m": round(min(d, SEE_M), 3)})
        clear = min(min(self.ray(b) for b in range(-10, 11, 5)), SEE_M)
        return sectors, round(clear, 3)


class SimCar:
    """The car client the runtime holds: only the track service and estop are reached (the rest is overridden)."""

    def __init__(self, sim):
        self.sim, self.calls = sim, []

    async def service(self, name, stype, args):
        self.calls.append((name, args))
        assert name == TRACK
        if args["command"] == "start":
            det = json.loads(args["args_json"])["id"]
            if det not in self.sim.answers:
                return SimpleNamespace(success=True, response={"ok": False, "result_json": json.dumps(
                    {"error": f"no detection {det!r}"})})
            self.sim.track = (det, self.sim.answers[det])
        else:
            self.sim.track = None
        return SimpleNamespace(success=True, response={"ok": True, "result_json": "{}"})

    async def estop(self):
        self.calls.append(("estop", None))


class SimRuntime(CarRuntime):
    """CarRuntime on the Sim: refresh, detect, the behaviours and the behaviour cancel are simulated."""

    def __init__(self, sim, lim=None, pivot_room_m=None, turn_shift_m=0.0):
        self.sim = sim
        self.moves = []
        self.pivot_room_m = pivot_room_m   # a turn stops on the bumper when depth sees less ahead (None: never)
        self.turn_shift_m = turn_shift_m   # each turn moves the centre this far along +x (B3's one-wheel pivot)
        super().__init__(SimCar(sim), CFG, lim or limits(), clock=lambda: sim.t, wall=lambda: 1000.0 + sim.t)

    async def refresh(self):
        s = self.sim
        sectors, clear = s.free()
        track = None
        if s.track is not None:
            rng, brg = s.rel(s.track[1])
            track = {"id": s.track[0], "state": "tracking" if s.visible(s.track[1]) else "lost",
                     "bearing_deg": round(brg, 2), "range_m": round(rng, 3)}
        doc = perception_doc(clear, stamp=1000.0 + s.t, frame_stamp=s.tick(), sectors=sectors, track=track)
        snap = Snapshot(s.t, doc, 0.05, {"behavior": None}, Pose(s.x, s.y, s.yaw), True, "idle")
        self.last = snap
        return snap

    async def detect(self, query):
        s = self.sim
        s.n += 1
        words = set(query.lower().split())
        dets, rejected = [], []
        for i, o in enumerate(s.objects):
            if not s.visible(i):
                continue
            rng, brg = s.rel(i)
            d = {"id": f"d{s.n}-{i}", "label": o["label"], "score": 0.9, "colour": {"name": o["colour"], "share": 0.8},
                 "range_m": round(rng, 3), "bearing_deg": round(brg, 2), "frame_stamp": s.t}
            s.answers[d["id"]] = i
            if o["label"] in words and (o["colour"] in words or not (words & {"red", "green", "blue", "yellow"})):
                dets.append(d)
            else:
                rejected.append({**d, "rejected": "colour"})
        return {"detections": dets, "rejected": rejected, "frame_stamp": s.tick(), "image": f"runs/sim/{s.n}.jpg",
                "backend": "sim", "emulated": True}

    async def _behave(self, kind, value, timeout_s, extra=None):   # extra: blind_ok, no matter in the sim
        self.on_move()
        s = self.sim
        self.moves.append((kind, value))
        if kind == "turn":
            if self.pivot_room_m is not None and s.free()[1] < self.pivot_room_m:
                s.tick()   # B3's pivot on one wheel swings the front forward: the bumper stops it at once
                return {"status": "stopped", "achieved": 0.0, "reason": "bumper"}
            s.yaw = math.radians(wrap_deg(math.degrees(s.yaw) + value))
            s.x += self.turn_shift_m
            s.tick()
            return {"status": "succeeded", "achieved": value}
        if kind == "drive":
            room = s.ray(0) - self.limits.margin_m if value > 0 else math.inf
            m = min(value, room)
            s.x += m * math.cos(s.yaw)
            s.y += m * math.sin(s.yaw)
            s.tick()
            return {"status": "succeeded" if m == value else "stopped", "achieved": round(m, 3),
                    **({} if m == value else {"reason": "bumper"})}
        assert kind == "approach" and s.track is not None
        rng, brg = s.rel(s.track[1])
        s.yaw += math.radians(brg)
        m = rng - value["stop_m"]
        rays = [(o, s.ray(o, objects=False)) for o in range(-30, 31)]
        room = min((d * math.cos(math.radians(o)) for o, d in rays
                    if d * math.sin(math.radians(abs(o))) <= CORRIDOR_HALF_M), default=math.inf) - self.limits.margin_m
        if room < m:                       # a wall in the corridor: the bumper stops the approach short
            m = max(0.0, room)
            s.x += m * math.cos(s.yaw)
            s.y += m * math.sin(s.yaw)
            s.tick()
            rng, brg = s.rel(s.track[1])
            return {"status": "stopped", "reason": "bumper", "achieved": None, "range_m": round(rng, 3),
                    "bearing_deg": round(brg, 2)}
        s.x += m * math.cos(s.yaw)
        s.y += m * math.sin(s.yaw)
        s.tick()
        rng, brg = s.rel(s.track[1])
        return {"status": "succeeded", "achieved": round(rng, 3), "range_m": round(rng, 3),
                "bearing_deg": round(brg, 2)}

    async def _cancel_quietly(self):
        pass

    async def stop(self):
        self.moves.append(("stop", None))
        return {"estop": "sent"}
