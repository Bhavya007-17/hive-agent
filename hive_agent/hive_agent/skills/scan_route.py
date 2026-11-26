"""scan_route(route_id): is the taught route clear or blocked? Read-only (the LiDAR car does not move).

precheck  the route is taught for this robot on this profile, on the body's lidar topic; the lidar is fresh
plan      check_fresh -> read x perception.scan_route.scans -> classify -> report (commit point)
classify  scan_classify.classify against the taught region and baseline; unknown (missing, malformed or stale
          data) is a SENSOR_STALE failure, never "clear"
result    {route_id, status: clear|blocked}; observation {kind: route_clear|route_blocked, entity_id, route_id}
          (hive fake_world.py execute, scan_route)"""
import re

from hive_agent.core.outcome import Outcome

from . import scan_classify as sc
from .base import ROUTE_NOT_TAUGHT, SENSOR_STALE, Skill, StepFailure, Verdict

_ID = re.compile(r"[a-z][a-z0-9_]*")


class ScanRoute(Skill):
    name = "scan_route"
    requires = ("lidar",)
    report_list = "routes"

    def listed(self, env, view, health):
        if env.sensor("lidar") is None:
            return ()
        return self._taught_ids(env, view.teach.routes,
                                lambda route_id: self.taught_problem(env, view, {"route_id": route_id}))

    def params_problem(self, params):
        if set(params) != {"route_id"}:
            return f"params must be exactly {{route_id}}, got {sorted(params)}"
        if not isinstance(params["route_id"], str) or not _ID.fullmatch(params["route_id"]):
            return f"route_id must be an id, got {params['route_id']!r}"
        return None

    def taught_problem(self, env, view, params):
        route = view.teach.route(params["route_id"], env.robot_id)
        if route is None:
            return ROUTE_NOT_TAUGHT, (f"route {params['route_id']} is not taught for {env.robot_id} on profile "
                                      f"{env.profile}: hive-agent teach route {env.robot_id} {params['route_id']}")
        sid, topic = env.sensor("lidar")[:2]
        if (route.sensor, route.topic) != (sid, topic):
            return ROUTE_NOT_TAUGHT, f"route taught on {route.sensor} {route.topic}, the body's lidar is {sid} {topic}"
        return None

    def plan(self, run, planner, rationale):
        n = run.view.perception.scan_route.scans
        steps = self.sensor_steps(run, "lidar", [(f"read_{k}", "read") for k in range(1, n + 1)])
        steps += [{"id": "classify", "primitive": "classify", "args": {"route_id": run.params["route_id"]}},
                  {"id": "report", "primitive": "report", "args": {}}]
        return self.make_plan(run, steps, planner, rationale)

    async def local_step(self, run, step):
        if step.primitive != "classify":
            return await super().local_step(run, step)
        route = run.view.teach.route(run.params["route_id"], run.env.robot_id)
        if route is None:
            raise StepFailure(ROUTE_NOT_TAUGHT, "the route is no longer taught", step.id)
        reads = [run.outputs[k] for k in sorted(run.outputs) if k.startswith("read_")]
        verdict = sc.classify(reads, route, run.view.perception.scan_route)
        run.log.write("classify", status=verdict.status, votes=verdict.votes, counts=list(verdict.counts),
                      reason=verdict.reason)
        if verdict.status == "unknown":
            raise StepFailure(SENSOR_STALE, verdict.reason, step.id)
        return verdict

    def verify(self, run):
        verdict = run.outputs.get("classify")
        if verdict is None or verdict.status not in ("clear", "blocked") or not run.outputs.get("report"):
            return Verdict("unknown", SENSOR_STALE, "no classification of fresh scans")
        return Verdict("pass")

    def outcome(self, run, verdict):
        route, status = run.params["route_id"], run.outputs["classify"].status
        return Outcome("succeeded", {"route_id": route, "status": status},
                       observations=[{"kind": f"route_{status}", "entity_id": route, "route_id": route}])
