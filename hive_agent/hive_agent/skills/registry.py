"""The skills this core implements, and the table an instance serves: only the skills its body declares.

table(env) -> {name: (params_problem, coroutine function (ctx, params) -> Outcome, precheck (params, health) ->
(code, message) | None, report (health) -> (precheck without params, {fleet report list: ids}))}. gripper_set stays
a primitive (no skill here). A skill whose attempt is not a run_skill plan loop (map_area: an explore loop of many
plans; pick_object / place_object: plans built from in-run snapshots; search_object / approach_object: look plans built from each fresh frame) has
its own runner in RUNNERS.

B4: find_object and pursue_goal are served by capability, not by the body's list: every body with camera + depth +
drive and the behaviour primitive (capability_skills), so no body file (and no calibration digest) changes."""
import functools

from .base import run_skill
from .camera import CaptureImage, InspectArea
from .find_object import FindObject, PursueGoal, run_agent
from .map_area import MapArea, run_map_area
from .navigate import NavigateTo
from .pickplace import PickObject, PlaceObject, run_pick_object, run_place_object
from .scan_route import ScanRoute
from .seek import ApproachObject, SearchObject, run_seek

SKILLS = {s.name: s for s in (ScanRoute(), CaptureImage(), InspectArea(), NavigateTo(), MapArea(), PickObject(),
                              PlaceObject(), SearchObject(), ApproachObject(), FindObject(), PursueGoal())}
RUNNERS = {"map_area": run_map_area, "pick_object": run_pick_object, "place_object": run_place_object,
           "search_object": run_seek, "approach_object": run_seek, "find_object": run_agent, "pursue_goal": run_agent}
BY_CAPABILITY = ("find_object", "pursue_goal")


def capability_skills(body):
    """B4: the skills a body's capabilities give (camera + depth + drive and the behaviour primitive), whatever its
    skills list says."""
    from hive_agent.agent import tools
    return BY_CAPABILITY if tools.camera_tools_possible(tools.capabilities(body), body.primitives) else ()


def served_names(body):
    """The skill names an instance of this body serves: its listed skills this core implements, then those its
    capabilities give."""
    listed = [n for n in body.skills if n in SKILLS]
    return tuple(listed) + tuple(n for n in capability_skills(body) if n not in listed)


def table(env):
    out = {}
    for name in served_names(env.body):
        skill = SKILLS[name]
        out[name] = (skill.params_problem, functools.partial(RUNNERS.get(name, run_skill), skill, env),
                     functools.partial(skill.precheck, env), functools.partial(skill.report, env))
    return out
