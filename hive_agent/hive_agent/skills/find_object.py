"""B4: the agent's skills on a camera robot (camera + depth + drive with the behaviour primitive; registered by
capability, skills/registry.py capability_skills), each one run of the agent loop (hive_agent/agent):

find_object {query, stop_m?}: explore until the object is in view, drive up to it and stop facing it, stop_m from it
(approach.stop_distance_m, policy, when not given). Success only through the verifier, on a fresh frame:
  the car is stationary (no behaviour running, the cmd guard idle or estop, then calibration.rest_s + the coast);
  a detection of the query passes on a frame stamped after that (the detector's label and colour check);
  its range <= stop_m + approach.range_tol_m and |bearing| <= approach.bearing_tol_deg (policy).
  succeeded: result {found true, object {query, label, range_m, bearing_deg, xy_odom, image_ref, detector}, steps,
  source model | fallback} plus an object_seen observation (its attrs add new keys only).
  failed object_not_found (the agent gave up) or budget_exhausted (agent.max_steps or mission.time_budget_s): result
  {found false, steps, source, reason}; the car is stopped.

pursue_goal {goal}: free text; the loop runs with it as its goal and the tools as its only actions (the console's
anything-else). There is no verifier for a free-text goal, so it never succeeds: the model's done(summary) ends it
failed unverified (rule 6: success = a verifier passed on fresh sensor data). Without a model it gives up at once.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import re
from collections.abc import Mapping
from pathlib import Path

from hive_agent.act.agenticros import AgenticRosError
from hive_agent.agent import safety, tools
from hive_agent.agent.loop import FOUND, NOT_FOUND, UNVERIFIED, AgentLoop
from hive_agent.agent.runtime import CarRuntime
from hive_agent.calib import overlay
from hive_agent.calib.behavior import BehaviorConfigError, behavior_config
from hive_agent.core.outcome import Outcome
from hive_agent.llm import client as llm
from hive_agent.policy import load_policy, policy_path

from .base import SENSOR_STALE, AttemptLog, RecordingClient, Skill, lease_problem

FIND, PURSUE = "find_object", "pursue_goal"
OBJECT_NOT_FOUND = "object_not_found"
BUDGET_EXHAUSTED = "budget_exhausted"
UNVERIFIED_CODE = "unverified"
GAVE_UP = "gave_up"
CALIBRATION_DUE = "calibration_due"
QUERY = re.compile(r"^[A-Za-z][A-Za-z -]{0,%d}$" % (tools.QUERY_MAX - 1))
GOAL_MAX = 300
END_MARGIN_S = 15.0   # after the budget: the stop of a cut step, the stop at the end and the outcome (bound only)


def _hfov(body):
    fact = body.facts.get("camera.hfov_deg")
    return None if fact is None else fact.value


def find_params_problem(params):
    if not isinstance(params, Mapping) or "query" not in params or not set(params) <= {"query", "stop_m"}:
        got = sorted(params) if isinstance(params, Mapping) else params
        return f"params must be {{query, stop_m?}}, got {got}"
    q = params["query"]
    if not isinstance(q, str) or not QUERY.match(q.strip()) or not q.strip():
        return f"query must be words (letters, spaces, hyphens; at most {tools.QUERY_MAX}), got {q!r}"
    if "stop_m" in params:
        s = params["stop_m"]
        if not isinstance(s, (int, float)) or isinstance(s, bool) or not math.isfinite(s) or s <= 0:
            return f"stop_m must be a positive number of metres, got {s!r}"
    return None


def goal_params_problem(params):
    if not isinstance(params, Mapping) or set(params) != {"goal"}:
        got = sorted(params) if isinstance(params, Mapping) else params
        return f"params must be exactly {{goal}}, got {got}"
    g = params["goal"]
    if not isinstance(g, str) or not g.strip() or len(g) > GOAL_MAX:
        return f"goal must be text of 1..{GOAL_MAX} characters, got {g!r}"
    return None


def goal_limits(env, stop_m=None, now=None):
    """(behaviour configuration, Limits) of this body now; ValueError when the calibration is due."""
    cfg = behavior_config(env.root, env.robot_id, env.profile, now=now)
    limits = safety.limits_of(cfg, load_policy(policy_path(env.root)), _hfov(env.body))
    if stop_m is not None:
        limits = dataclasses.replace(limits, stop_m_default=float(stop_m))
    return cfg, limits


READY_CACHE_MAX = 16   # (root, robot, profile, hfov) entries: one per instance in a run, more only in tests
_READY = {}


def _inputs_digest(root):
    """sha256 of what goal_limits reads: every robots/**/*.yaml (body, overlays, self) and the policy file."""
    h = hashlib.sha256()
    for path in sorted(root.joinpath("robots").rglob("*.yaml")) + [policy_path(root)]:
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            continue
        h.update(f"{path.relative_to(root)}\0{len(data)}\0".encode() + data)
    return h.hexdigest()


def _age_check(env, cfg):
    """now -> the reason a calibrated configuration is due at that time (its overlay aged out), else None."""
    args = (overlay.read_self(env.root, env.robot_id), cfg["body_digest"], env.profile,
            cfg["policy"]["calibration.max_age_h"])
    return lambda now: overlay.calibration_due(*args, now)


def ready_limits(env, now=None):
    """The Limits of goal_limits(env) for the fleet report and the precheck (ValueError when the calibration is due),
    built again only when robots/ or the policy changed or a calibrated configuration aged out: a status call judges
    every skill within the supervisor's call timeout, and one build reads seven YAML files (~0.3 s on the laptop)."""
    key = (str(env.root.resolve()), env.robot_id, env.profile, _hfov(env.body))
    digest = _inputs_digest(env.root)
    hit = _READY.get(key)
    if hit is not None and hit[0] == digest and (hit[3] is None or hit[3](now) is None):
        _, limits, due, _ = hit
    else:
        try:
            cfg, limits = goal_limits(env, now=now)
            due, recheck = None, _age_check(env, cfg)
        except BehaviorConfigError:
            raise
        except ValueError as exc:
            limits, due, recheck = None, str(exc), None
        if len(_READY) >= READY_CACHE_MAX:
            _READY.clear()
        _READY[key] = (digest, limits, due, recheck)
    if due is not None:
        raise ValueError(due)
    return limits


class _AgentSkill(Skill):
    requires = ("camera",)
    report_list = None
    failure_codes = (OBJECT_NOT_FOUND, BUDGET_EXHAUSTED, UNVERIFIED_CODE, GAVE_UP, CALIBRATION_DUE, SENSOR_STALE)

    def _problem(self, env, health, params=None):
        problem = self._sensor_setup_problem(env)
        if problem is not None:
            return problem
        if not tools.camera_tools_possible(tools.capabilities(env.body), env.body.primitives):
            return "not_ready", f"{self.name} needs camera + depth + drive and the behaviour primitive"
        try:
            limits = ready_limits(env)
        except BehaviorConfigError as exc:
            return "not_ready", str(exc)
        except ValueError as exc:
            return CALIBRATION_DUE, f"{exc}: run scripts/calibrate.py (a self-calibration is a mission)"[:300]
        stop_m = (params or {}).get("stop_m")
        if stop_m is not None and not limits.stop_m_min <= stop_m <= limits.stop_m_max:
            return "bad_params", (f"stop_m {stop_m:g} is outside [{limits.stop_m_min:g}, {limits.stop_m_max:g}] m "
                                  f"(the depth bumper's stop .. vantage.max_m, policy)")
        problem = self._stale_problem(env, health)
        if problem is not None:
            return problem
        if health.guard_mode not in ("idle", "estop"):
            return "not_ready", (f"the car is not stationary: the cmd guard's mode is {health.guard_mode} in the "
                                 "cached health, not idle or estop")
        return lease_problem(health)

    def precheck(self, env, params, health):
        return self._problem(env, health, params)

    def ready_problem(self, env, view, error, health):
        return self._problem(env, health)


class FindObject(_AgentSkill):
    name = FIND

    def params_problem(self, params):
        return find_params_problem(params)


class PursueGoal(_AgentSkill):
    name = PURSUE

    def params_problem(self, params):
        return goal_params_problem(params)


def elapsed_bound(env, view=None, name=FIND):
    """The worst-case seconds of one attempt: the loop cuts any decision or step at agent.time_budget_s (policy),
    then stops the car; END_MARGIN_S covers that stop and the outcome."""
    return load_policy(policy_path(env.root)).value("agent.time_budget_s") + END_MARGIN_S


def model_client(env, limits, log):
    """The model of one attempt, None without a configured endpoint: each decision may take agent.llm_timeout_s."""
    if env.llm_config is None:
        return None
    return llm.LlmClient(env.llm_config, log=log, timeout_s=limits.llm_timeout_s,
                         **({"transport": env.llm_transport} if env.llm_transport else {}))


# ------------------------------------------------------------------ the verifier


async def verify(runtime, limits, query, detection_id, det, stop_m, _query=None):
    """finish's check (module doc) on a fresh frame; {"verified": bool, ...} with what was measured."""
    frame_after, why = await runtime.stationary_frame()
    if frame_after is None:
        return {"verified": False, "why": why}
    try:
        body = await runtime.detect(query)
    except AgenticRosError:
        raise
    except Exception as exc:  # noqa: BLE001 - a refused detect is a failed check, the loop goes on
        return {"verified": False, "why": f"detect: {exc}"[:300]}
    stamp = body.get("frame_stamp")
    if stamp is None or stamp < frame_after:
        return {"verified": False, "why": f"the detect frame {stamp} is older than the stationary frame {frame_after}"}
    stop_m = limits.stop_m_default
    seen = []
    for d in body.get("detections", []):
        rng, brg = d.get("range_m"), d.get("bearing_deg")
        ok = rng is not None and brg is not None and rng <= stop_m + limits.range_tol_m and \
            abs(brg) <= limits.bearing_tol_deg
        seen.append({"id": d["id"], "label": d.get("label"), "range_m": rng, "bearing_deg": brg,
                     "colour": (d.get("colour") or {}).get("name"), "score": d.get("score"), "passes": ok})
    passing = [s for s in seen if s["passes"]]
    common = {"frame_stamp": stamp, "stationary_frame": frame_after, "image": body.get("image"),
              "detector": body.get("backend"), "emulated": body.get("emulated"), "stop_m": stop_m,
              "range_tol_m": limits.range_tol_m, "bearing_tol_deg": limits.bearing_tol_deg}
    if not passing:
        why = "no detection of the query in the fresh frame" if not seen else \
            "no detection of the query within stop_m + range_tol_m and bearing_tol_deg"
        return {"verified": False, "why": why, "seen": seen[:6], **common}
    best = min(passing, key=lambda s: abs(s["bearing_deg"]))
    snap = runtime.last
    xy = None
    if snap is not None and snap.pose is not None:
        h = snap.pose.yaw + math.radians(best["bearing_deg"])
        xy = [round(snap.pose.x + best["range_m"] * math.cos(h), 3), round(snap.pose.y + best["range_m"] * math.sin(h), 3)]
    return {"verified": True, "detection": best, "xy_odom": xy, **common}


# ------------------------------------------------------------------ one attempt


def _body_brief(env, cfg, limits, caps):
    slf = cfg["self"]
    return {"capabilities": sorted(caps), "primitives": sorted(env.body.primitives),
            "self_measured": {"cruise_v_mps": slf["cruise"]["v_achieved_mps"],
                              "cruise_w_radps": slf["cruise"]["w_achieved_radps"], "coast_m": limits.coast_m,
                              "camera_height_m": slf["camera"]["height_m"],
                              "camera_pitch_down_deg": slf["camera"]["pitch_down_deg"]},
            "camera_hfov_deg": limits.hfov_deg, "depth_bumper_basis": limits.basis}


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "object"


async def run_agent(skill, env, ctx, params):
    """One attempt of find_object / pursue_goal (module doc): the instance's coroutine (ctx: core.skills.SkillContext)."""
    log = AttemptLog(env.runs_dir / (ctx.run_id or "no_run") / f"{ctx.attempt_id}.jsonl")
    log.write("attempt", robot_id=env.robot_id, skill=skill.name, params=params, profile=env.profile,
              body_digest=env.body.digest)
    find = skill.name == FIND
    try:
        cfg, limits = goal_limits(env, params.get("stop_m") if find else None)
    except (BehaviorConfigError, ValueError) as exc:
        code = CALIBRATION_DUE if "calibration_due" in str(exc) else "not_ready"
        return _end(log, Outcome("failed", {"found": False} if find else {}, {"code": code, "message": str(exc)[:300]}))
    caps = tools.capabilities(env.body)
    mode = tools.FIND if find else tools.GOAL
    tool_list = tools.build(caps, env.body.primitives, limits, mode)
    query = params["query"].strip() if find else None
    goal = (f"find the {query} and stop facing it, {limits.stop_m_default:g} m from it" if find
            else params["goal"].strip())
    client = RecordingClient(ctx.client, log)
    runtime = CarRuntime(client, cfg, limits, log=log.write, on_move=ctx.mark_effect)
    model = model_client(env, limits, log.llm)
    log.write("agent_setup", mode=mode, goal=goal, query=query, limits=limits.as_dict(),
              sources=[list(s) for s in limits.sources], tools=tools.names(tool_list),
              model=None if model is None else model.chain.describe())

    async def verifier(detection_id, det, stop_m, q):
        return await verify(runtime, limits, query or q, detection_id, det, stop_m)

    loop = AgentLoop(goal=goal, query=query, tools=tool_list, runtime=runtime, verifier=verifier, limits=limits,
                     body=_body_brief(env, cfg, limits, caps), model=model, log=log.write, mode=mode,
                     on_step=lambda rec: ctx.progress(rec["k"] / max(limits.max_steps, 1)))
    try:
        res = await loop.run()
    except AgenticRosError as exc:
        stopped = await loop._stop_quietly()
        moved = ctx.effect_possible
        log.write("agent_stop", stop=stopped)
        return _end(log, Outcome("uncertain" if moved else "failed", {"found": False} if find else {},
                                 {"code": exc.code, "message": str(exc)[:300]}))
    if ctx.effect_possible and res.status != FOUND:
        log.write("agent_stop", stop=await loop._stop_quietly())
    base = {"steps": res.steps, "source": res.source, "model_steps": res.model_steps,
            "fallback_steps": res.fallback_steps, "elapsed_s": res.elapsed_s}
    if res.status == FOUND:
        v = res.verified
        det = v["detection"]
        obj = {"query": query, "label": det["label"], "range_m": det["range_m"], "bearing_deg": det["bearing_deg"],
               "xy_odom": v.get("xy_odom"), "image_ref": v.get("image"), "detector": v.get("detector")}
        observation = {"kind": "object_seen", "entity_id": f"{_slug(query)}_1", "label": det["label"],
                       "attrs": {"profile": query, "confidence": det.get("score"), "query": query,
                                 "detector": v.get("detector"), "range_m": det["range_m"],
                                 "bearing_deg": det["bearing_deg"], "xy_odom": v.get("xy_odom"),
                                 "image_ref": v.get("image"), "frame": "vo_odom", "colour": det.get("colour"),
                                 "emulated": v.get("emulated")}}
        return _end(log, Outcome("succeeded", {"found": True, "object": obj, **base}, None, [observation]))
    if res.status == UNVERIFIED:
        return _end(log, Outcome("failed", {"done": True, "summary": res.summary, "verified": False, **base},
                                 {"code": UNVERIFIED_CODE, "message": "the model called done: a free-text goal has no "
                                                                      "verifier, so it cannot succeed"}))
    code = OBJECT_NOT_FOUND if res.status == NOT_FOUND else BUDGET_EXHAUSTED
    if not find and res.status == NOT_FOUND:
        code = GAVE_UP
    result = {"found": False, "reason": res.reason, **base} if find else {"done": False, "reason": res.reason, **base}
    return _end(log, Outcome("failed", result, {"code": code, "message": res.reason[:300]}))


def _end(log, out):
    log.write("outcome", status=out.status, result=out.result, error=out.error, observations=out.observations)
    return out

