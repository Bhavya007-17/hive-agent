"""The agent loop (B4): a goal in words; the model calls one tool per turn until a verifier passes, it gives up, or a
budget ends it.

    AgentLoop(goal=..., query=..., tools=..., runtime=..., verifier=..., limits=..., body=..., model=..., log=...)
    await loop.run() -> LoopResult

Each turn: refresh the sensors (runtime.refresh), then ask for one call: the model (llm/client.py call_tools: the
system prompt holds the body summary, the goal and the rules; the turn's message holds the goal, elapsed time vs the
budget, the odometry pose, the last result, the query's detections, free space by sector, the visited cells and
headings, the last steps, and the latest look's scene: a vision model's words about its frame, labelled a description,
not a measurement), or the deterministic policy (fallback.py) when no model is configured or after its two
invalid replies (one call_tools: a reply and its repair), labelled fallback from then on. safety.check judges the
call; a refusal is the step's result (the loop goes on). Otherwise the runtime runs it and returns what the sensors
measured. finish runs the verifier on fresh sensor data: passed is the only success; failed is a result, the loop
goes on. give_up ends not found; done (a free-text goal's) ends unverified. At most agent.max_steps steps (policy)
and agent.time_budget_s. Every step is one `agent_step` line of the attempt log (the console prints them live).
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field

from . import fallback as fallback_policy, safety
from .tools import FIND
from .world import World

MODEL, FALLBACK = "model", "fallback"
FOUND, NOT_FOUND, ABORTED, UNVERIFIED = "found", "not_found", "aborted", "unverified"
RESULT_TEXT_MAX = 900
SCENE_KEYS = ("scene", "scenes")   # a look's / scan's scene: shown once, under the observation's scene

SYSTEM_RULES = (
    "You are the agent of one robot. You reach the goal by calling exactly one tool per reply. The robot's code checks "
    "each call before it runs and answers with what its sensors measured. You never invent detections, ids, "
    "coordinates, objects or limits: use detection ids from 'detections' and numbers within each tool's schema. The "
    "goal succeeds only through finish(detection_id), which a verifier checks on a fresh camera frame; if it fails, "
    "keep going. Headings are degrees in the odometry frame (0 = where the robot faced at the start, counter-clockwise "
    "positive); bearings are degrees relative to the robot's current heading (positive = left). The object may be out "
    "of view at the start. To search: scan where you stand first (unless scanned_here is true: a scan started within "
    "visited.cell_m of here); then explore about 1 m along the heading in explore_leads (that scan's open headings) "
    "with the most new_cells: the ground within seen_m (Limits) of that leg's end not looked at yet, where the object "
    "can still be; the longest clearance is often where the camera already looked. Scan again there. A larger scan "
    "step_deg (up to scan_step_max_deg in Limits, the camera's field of view) takes fewer looks. Every step takes time "
    "(the history says how long each took): plan your steps against time_budget_s. A refused call says why: choose "
    "another. Stay within the time, path and radius budgets; give_up when the goal cannot be reached. 'scene' is a "
    "vision model's description of the latest look's camera frame (or each scan heading's): a hint about walls, open "
    "floor and objects for choosing where to look or go next, not a measurement; distances and clearances come from "
    "free_space and detections, and only a detection id can be approached or finished."
)


@dataclass
class LoopResult:
    status: str                    # found | not_found | aborted | unverified
    reason: str
    steps: int
    source: str                    # model: every decision was the model's | fallback: the policy made some or all
    model_steps: int = 0
    fallback_steps: int = 0
    switched_at: int | None = None
    verified: dict | None = None   # the verifier's passing answer (found only)
    summary: str | None = None     # done's summary (unverified only)
    elapsed_s: float = 0.0
    history: list = field(default_factory=list)


def _short(value, limit=RESULT_TEXT_MAX):
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def for_model(outcome):
    """A step's outcome as the model reads it in last and history: without its scene (shown under scene)."""
    return {k: v for k, v in outcome.items() if k not in SCENE_KEYS} if isinstance(outcome, dict) else outcome


def scene_view(world):
    """The observation's scene: the latest look's or scan's descriptions, labelled (a vision model's words, not a
    measurement), with the step that took them and whether the robot moved since; {absent, step} when none of its
    views had one; None before any look."""
    s = world.scene
    if s is None:
        return None
    said = [v for v in s["views"] if v.get("text")]
    if not said:
        why = next((v.get("absent") for v in reversed(s["views"]) if v.get("absent")), "no description")
        return {"absent": why, "step": s["step"]}
    models = ", ".join(sorted({str(v.get("model")) for v in said}))
    return {"what": f"scene (vision model {models}: a description, not a measurement)", "step": s["step"],
            "moved_since": s["moved_since"],
            "views": [{"heading_deg": v.get("heading_deg"), "frame": v.get("frame_stamp"), "text": v["text"]}
                      for v in said]}


def free_summary(snap, limits, group_deg=10.0):
    """Free space by bearing group (group_deg wide, right to left): nearest obstacle and farthest floor seen, metres
    from the camera; plus the clearance ahead on the bumper's basis. None when depth gives no floor fit."""
    free = snap.free()
    if free is None:
        why = (snap.perception or {}).get("error") or ((snap.perception or {}).get("floor") or {}).get("why")
        return {"measured": False, "why": why}
    groups = {}
    for s in free.get("sectors", []):
        key = math.floor(s["bearing_deg"] / group_deg) * group_deg + group_deg / 2
        g = groups.setdefault(key, {"bearing_deg": key, "nearest_m": None, "floor_seen_m": None})
        if s.get("nearest_m") is not None:
            g["nearest_m"] = s["nearest_m"] if g["nearest_m"] is None else min(g["nearest_m"], s["nearest_m"])
        if s.get("floor_seen_m") is not None:
            g["floor_seen_m"] = s["floor_seen_m"] if g["floor_seen_m"] is None else max(g["floor_seen_m"],
                                                                                         s["floor_seen_m"])
    return {"measured": True, "ahead_clear_m": snap.clear_ahead(limits.basis), "basis": limits.basis,
            "room_ahead_m": round(limits.forward_room(snap.clear_ahead(limits.basis)), 3),
            "sectors": [groups[k] for k in sorted(groups)]}


class AgentLoop:
    def __init__(self, *, goal, query, tools, runtime, verifier, limits, body, model=None, log=None, mode=FIND,
                 clock=time.monotonic, on_step=None):
        self.goal, self.query, self.tools, self.runtime = goal, query, tools, runtime
        self.verifier, self.limits, self.body, self.model, self.mode = verifier, limits, body, model, mode
        self.log = log or (lambda kind, **fields: None)
        self.clock = clock
        self.on_step = on_step or (lambda record: None)
        self.world = World(cell_m=limits.cell_m)
        self.source = MODEL if (model is not None and getattr(model, "configured", True)) else FALLBACK
        self.switched_at = None if self.source == MODEL else 0
        self.counts = {MODEL: 0, FALLBACK: 0}
        self.last = None
        self.t0 = None

    # ----------------------------------------------------------------------------------------------- prompts
    def system_prompt(self):
        return (SYSTEM_RULES + "\n\nBody: " + json.dumps(self.body, sort_keys=True, default=str)
                + "\nLimits: " + json.dumps(self.limits.as_dict(), sort_keys=True)
                + f"\nGoal: {self.goal}" + (f"\nObject query: {self.query}" if self.query else ""))

    def observation(self, snap, k):
        w = self.world
        dets = [{key: d.get(key) for key in ("id", "label", "bearing_deg", "range_m", "colour", "passes",
                                             "heading_deg", "xy", "step")} | {"current": d["id"] in w.current}
                for d in w.detections.values()][-12:]
        history = [f"{s[0]} [{s[1]}] {s[2]}({_short(s[3], 120)}) {w.step_s.get(s[0], 0.0):g} s -> "
                   f"{_short(for_model(s[4]), 200)}" for s in w.steps[-self.limits.history_steps:]]
        last = None if self.last is None else for_model(self.last[2])
        return {
            "goal": self.goal, "object_query": self.query, "step": k, "max_steps": self.limits.max_steps,
            "elapsed_s": round(self.clock() - self.t0, 1), "time_budget_s": self.limits.time_budget_s,
            "path_m": round(w.path_m, 3), "path_budget_m": self.limits.path_budget_m, "radius_m": self.limits.radius_m,
            "pose_vo": None if snap.pose is None else {**snap.pose.as_dict(w.start), "vo_ok": snap.vo_ok},
            "last": None if self.last is None else {"tool": self.last[0], "args": self.last[1],
                                                    "result": json.loads(_short(last, 2000))
                                                    if len(_short(last, 2000)) < 2000 else _short(last)},
            "detections": dets, "free_space": free_summary(snap, self.limits),
            "visited": w.visited_summary(), "scanned_here": w.scan_near() is not None,
            "explore_leads": fallback_policy.leads(w, self.limits), "history": history,
            "sensor_problems": list(snap.problems), "scene": scene_view(w),
        }

    # ------------------------------------------------------------------------------------------------ decide
    async def _decide(self, snap, k):
        """(name, args, source, meta) of the next call."""
        if self.source == MODEL:
            messages = [{"role": "system", "content": self.system_prompt()},
                        {"role": "user", "content": json.dumps(self.observation(snap, k), sort_keys=True,
                                                               default=str)}]
            call = await asyncio.to_thread(self.model.call_tools, messages, self.tools, self.limits.invalid_replies)
            meta = {"model": call.model, "endpoint": call.endpoint, "latency_ms": call.latency_ms, "usage": call.usage,
                    "prompt_sha256": call.prompt_sha256, "attempts": call.attempts, "errors": list(call.errors)}
            if call.ok:
                return call.name, call.args, MODEL, meta
            self.source, self.switched_at = FALLBACK, k
            self.log("agent_switch", step=k, to=FALLBACK, why=f"the model gave no valid call ({call.source}): "
                                                              f"{call.errors[-1] if call.errors else ''}"[:300])
            name, args = fallback_policy.next_call(self.world, snap, self.limits, self.mode)
            return name, args, FALLBACK, {**meta, "switched": True}
        name, args = fallback_policy.next_call(self.world, snap, self.limits, self.mode)
        return name, args, FALLBACK, {}

    # --------------------------------------------------------------------------------------------------- run
    async def run(self) -> LoopResult:
        self.t0 = self._step_t0 = self.clock()
        k = 0
        try:
            while True:
                snap = await self.runtime.refresh()
                self.world.at(snap.pose, k)
                elapsed = self.clock() - self.t0
                if k >= self.limits.max_steps:
                    return self._end(ABORTED, f"agent.max_steps {self.limits.max_steps} (policy) reached", k)
                if elapsed >= self.limits.time_budget_s:
                    return self._end(ABORTED, f"agent.time_budget_s {self.limits.time_budget_s:g} s (policy) used",
                                     k)
                k += 1
                self._step_t0 = self.clock()
                self.world.step_cells[k] = self.world.cell()
                try:
                    name, args, source, meta = await asyncio.wait_for(self._decide(snap, k), self._remaining())
                except TimeoutError:
                    return self._end(ABORTED, f"agent.time_budget_s {self.limits.time_budget_s:g} s (policy) used "
                                              f"while deciding step {k}", k - 1)
                self.counts[source] += 1
                refusal = safety.check(name, args, self.tools, snap, self.world, self.limits,
                                       self.clock() - self.t0, query=args.get("query", self.query), goal=self.goal)
                self._retrace = safety.retrace_m(snap, self.world, self.limits)
                if refusal is not None:
                    outcome = refusal.as_dict()
                    self._fold_refusal(name, args, refusal)
                else:
                    try:
                        outcome = await asyncio.wait_for(self._execute(name, args, k), self._remaining())
                    except TimeoutError:
                        stopped = await self._stop_quietly()
                        self._record(k, source, name, args, {"status": "cut", "reason": "the time budget ended during "
                                                             "this step: stopped", "stop": stopped}, meta)
                        return self._end(ABORTED, f"agent.time_budget_s {self.limits.time_budget_s:g} s (policy) "
                                                  f"used during step {k} ({name}): stopped", k)
                self._record(k, source, name, args, outcome, meta)
                if refusal is None:
                    if name == "finish" and outcome.get("verified"):
                        return self._end(FOUND, "the verifier passed on a fresh frame", k, verified=outcome)
                    if name == "give_up":
                        return self._end(NOT_FOUND, args["reason"], k)
                    if name == "done":
                        return self._end(UNVERIFIED, "done: no verifier for this goal", k, summary=args["summary"])
        except asyncio.CancelledError:
            await asyncio.shield(self._stop_quietly())
            raise

    def _remaining(self):
        """Seconds left of the time budget (at least a tick, so a step that starts is never handed zero)."""
        return max(0.01, self.limits.time_budget_s - (self.clock() - self.t0))

    async def _stop_quietly(self):
        try:
            return await self.runtime.stop()
        except Exception as exc:  # noqa: BLE001 - the instance's own safety stop follows a cancel anyway
            return {"stop_error": f"{type(exc).__name__}: {exc}"[:200]}

    def _end(self, status, reason, k, verified=None, summary=None):
        source = MODEL if self.counts[FALLBACK] == 0 and self.switched_at is None else FALLBACK
        res = LoopResult(status, reason, k, source, self.counts[MODEL], self.counts[FALLBACK], self.switched_at,
                         verified, summary, round(self.clock() - self.t0, 2),
                         [{"k": s[0], "source": s[1], "tool": s[2], "args": s[3], "result": s[4]}
                          for s in self.world.steps])
        self.log("agent_end", status=status, reason=reason, steps=k, source=source, model_steps=res.model_steps,
                 fallback_steps=res.fallback_steps, switched_at=self.switched_at, elapsed_s=res.elapsed_s)
        return res

    def _record(self, k, source, name, args, outcome, meta):
        self.world.steps.append((k, source, name, args, outcome))
        self.world.step_s[k] = round(self.clock() - self._step_t0, 1)
        self.last = (name, args, outcome)
        record = {"k": k, "source": source, "tool": name, "args": args, "result": outcome,
                  "elapsed_s": round(self.clock() - self.t0, 2), **({"llm": meta} if meta else {})}
        self.log("agent_step", **record)
        self.on_step(record)

    def _fold_refusal(self, name, args, refusal):
        if name == "explore" and refusal.code == "blocked":
            self.world.mark_blocked(self.world.cell(), args["heading_deg"])

    # -------------------------------------------------------------------------------------------- execution
    async def _execute(self, name, args, k):
        rt, w = self.runtime, self.world
        query = args.get("query", self.query)
        if name == "look":
            out = await rt.look(query)
            self._fold_look(out, k)
            snap = rt.last
            w.viewed(w.pose, (snap.free() or {}).get("sectors") if snap is not None else None, self.limits.seen_m)
            return out
        if name == "scan":
            out = await rt.scan(args["step_deg"], query)
            w.last_turn = rt.last_turn
            self._fold_scan(out, k)
            return out
        if name in ("turn", "drive"):
            w.moved()
            back = name == "turn" and safety.is_turn_back(args, w, self.limits)
            escape = name == "drive" and args["m"] < 0 and rt.last is not None and safety.front_blind(rt.last)
            out = await (rt.turn(args["deg"], back=back) if name == "turn" else rt.drive(args["m"], escape=escape))
            w.last_turn = rt.last_turn
            if name == "drive" and args["m"] < 0:
                w.reversed(out.get("achieved"), self._retrace, asked_m=args["m"])
            elif name == "drive":
                w.drove(out.get("achieved"))
            return out
        if name == "explore":
            w.moved()
            out = await rt.explore(args["heading_deg"], args["max_m"])
            w.last_turn = rt.last_turn
            if out.get("status") == "blocked" or (out.get("status") == "failed" and "turn" in out):
                w.mark_blocked(w.step_cells.get(k), args["heading_deg"])   # its turn stopped: not from here
            w.drove((out.get("drive") or {}).get("achieved"))
            return out
        if name == "approach":
            w.moved()
            w.stop_m = args["stop_m"]
            det = w.detections[args["detection_id"]]
            out = await rt.approach(args["detection_id"], args["stop_m"], query, det)
            w.approached(self.limits.bearing_tol_deg)
            return out
        if name == "stop":
            return await rt.stop()
        if name == "finish":
            det = w.detections[args["detection_id"]]
            out = await self.verifier(args["detection_id"], det, self.limits.stop_m_default, query)
            return {"detection_id": args["detection_id"], **out}
        if name in ("give_up", "done"):
            return {"ended": name}
        raise ValueError(f"no execution for tool {name!r}")

    def _fold_look(self, out, k):
        pose = out.get("pose")
        if pose is not None:
            self.world.at(pose, k)
        if self.world.pose is not None:
            self.world.looked(math.degrees(self.world.pose.yaw))
        self.world.saw(out.get("detections_raw", []), k)
        if out.get("scene") is not None:
            self.world.described([{"heading_deg": None if self.world.pose is None else
                                   round(math.degrees(self.world.pose.yaw), 1), **out["scene"]}], k)
        out.pop("pose", None)
        out.pop("detections_raw", None)

    def _fold_scan(self, out, k):
        w = self.world
        start = None if w.pose is None else (w.pose.x, w.pose.y)
        entries = out.pop("entries", [])
        headings = []
        for entry in entries:
            if entry.get("pose") is not None:
                w.at(entry["pose"], k)
            if w.pose is not None:
                heading = math.degrees(w.pose.yaw)
                w.looked(heading)
                w.viewed(w.pose, entry.get("sectors"), self.limits.seen_m)
                headings.append((heading, entry.get("clear_m")))
            w.saw(entry.get("detections_raw", []), k)
        if headings and start is not None:
            w.scan_from(start, headings, None if w.pose is None else (w.pose.x, w.pose.y))
        if out.get("scenes"):
            w.described(out["scenes"], k)
