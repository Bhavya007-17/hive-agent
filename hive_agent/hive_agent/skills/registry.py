"""The skills this core implements, and the table an instance serves: only the skills its body declares.

table(env) -> {name: (params_problem, coroutine function (ctx, params) -> Outcome, precheck (params, health) ->
(code, message) | None, report (health) -> (precheck without params, {fleet report list: ids}))}. gripper_set stays
a primitive (no skill here). A skill whose attempt is not a run_skill plan loop (map_area: an explore loop of many
plans; pick_object / place_object: plans built from in-run snapshots; search_object / approach_object: look plans built from each fresh frame) has
its own runner in RUNNERS."""
import functools

from .base import run_skill
from .camera import CaptureImage, InspectArea
from .map_area import MapArea, run_map_area
from .navigate import NavigateTo
from .pickplace import PickObject, PlaceObject, run_pick_object, run_place_object
from .scan_route import ScanRoute
from .seek import ApproachObject, SearchObject, run_seek

SKILLS = {s.name: s for s in (ScanRoute(), CaptureImage(), InspectArea(), NavigateTo(), MapArea(), PickObject(),
                              PlaceObject(), SearchObject(), ApproachObject())}
RUNNERS = {"map_area": run_map_area, "pick_object": run_pick_object, "place_object": run_place_object,
           "search_object": run_seek, "approach_object": run_seek}


def table(env):
    out = {}
    for name in env.body.skills:
        skill = SKILLS.get(name)
        if skill is None:
            continue
        out[name] = (skill.params_problem, functools.partial(RUNNERS.get(name, run_skill), skill, env),
                     functools.partial(skill.precheck, env), functools.partial(skill.report, env))
    return out
