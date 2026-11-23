"""The skills this core implements, and the table an instance serves: only the skills its body declares.

table(env) -> {name: (params_problem, coroutine function (ctx, params) -> Outcome, precheck (params, health) ->
(code, message) | None)}. gripper_set stays a primitive (no skill here); pick/place are later."""
import functools

from .base import run_skill
from .camera import CaptureImage, InspectArea
from .navigate import NavigateTo
from .scan_route import ScanRoute

SKILLS = {s.name: s for s in (ScanRoute(), CaptureImage(), InspectArea(), NavigateTo())}


def table(env):
    out = {}
    for name in env.body.skills:
        skill = SKILLS.get(name)
        if skill is None:
            continue
        out[name] = (skill.params_problem, functools.partial(run_skill, skill, env),
                     functools.partial(skill.precheck, env))
    return out
