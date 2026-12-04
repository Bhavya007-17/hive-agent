#!/usr/bin/env python3
"""The A9 timeouts gate: the pinned Executive catalog gives every served skill the agent's worst-case time.

    timeouts_check.py [--profile laptop|desktop]... [--catalog FILE] [--commit SHA] [--hive-repo DIR] [--root DIR]

For every robot of fleet.<profile>.yaml and every skill its body serves (the body's skills this core implements:
hive_agent.skills.registry, as the instance's served_skills), the agent's worst-case elapsed bound on the
profile's arena is
    run_skill skills  base.elapsed_bound, the A4 formula: (attempt_budget + 1) runs of the template plan, and per
                      recovery the re-read wait and one LLM choice; navigate_to on a stand-in place (in memory, never
                      written: the plan's time does not depend on the pose); capture_image and inspect_area on a
                      stand-in area in a stand-in camera pose epoch (A13: their plan needs a taught area that holds;
                      the epoch lives in a temporary runs dir, never the repo's)
    map_area          map_area.elapsed_bound: the time budget, the longest tail past the last budget check, the
                      final save; the worst of perception.map_area.areas
    pick_object,      pickplace.elapsed_bound: every plan one attempt can publish, each loop (turns, moves) at its
    place_object      most iterations (A11); no LLM choice and no recovery
    search_object,    seek.elapsed_bound: every look plan one attempt can publish, each loop at its most iterations;
    approach_object   approach at most max_elapsed_s plus the iteration begun before it and two stops (A13). They are
                      agent only: the A13 operator console (scripts/a13_console.py) sends them, never the Executive,
                      so Hive's catalog does not hold them and the row is NOT IN CATALOG with the bound the console
                      waits
A step counts at its own timeout (save_map SAVE_MAP_TIMEOUT_S, timed_move its duration + settle), each plan adds
LOCAL_STEP_S, each LLM choice the client's timeout; the transport's margins past a timeout are not counted
(DECISIONS A9). The catalog is backend/hive_exec/catalog.py of the pinned Hive commit (scripts/pins.sh, read with
git show), or a --catalog copy (the bad case). Each row is PASS when timeout_s >= the bound, FAIL when it is below
or the served skill is not in the catalog (an agent-only skill: NOT IN CATALOG), NOT CHECKED when the profile's
fleet or arena file is missing, a body does not load, the skill cannot run on the profile (its precheck's reason) or
timeout_s is not a number. Exit 0 only when every row is PASS or NOT IN CATALOG; 2 when the catalog cannot be read."""
import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

import contract_diff as cd
from fleet import FleetError, load_fleet, validate_fleet

ROOT = Path(__file__).resolve().parent.parent
_AGENT_PACKAGE = str(ROOT / "hive_agent")
if _AGENT_PACKAGE not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, _AGENT_PACKAGE)
from hive_agent.body.loader import BodyLoadError, load_body  # noqa: E402
from hive_agent.skills import base, camera_pose, find_object, map_area, navigate, pickplace, registry, seek  # noqa: E402
from hive_agent.teach import model as teach_model  # noqa: E402

PROFILES = ("laptop", "desktop")
PASS, FAIL, NOT_CHECKED, NOT_IN_CATALOG = "PASS", "FAIL", "NOT CHECKED", "NOT IN CATALOG"
PROBE = "bound_probe"  # the id of every probe param: a plan's time does not depend on what it names
PROBE_PARAMS = {"navigate_to": {"location_id": PROBE, "route_id": None},
                "inspect_area": {"area_id": PROBE, "object_query": {"label": PROBE}},
                "capture_image": {"area_id": PROBE},
                "scan_route": {"route_id": PROBE}}
STAND_IN_EPOCH = "20000101T000000Z-000000"   # the stand-in area's camera pose epoch (A13)
CAMERA_SKILLS = ("capture_image", "inspect_area")  # a template plan that needs a taught area holding in the epoch
OWN_BOUND = ("map_area", "pick_object", "place_object", "search_object", "approach_object",
             "find_object", "pursue_goal")  # registry.RUNNERS: an attempt that is not a template plan
AGENT_ONLY = (seek.SEARCH, seek.APPROACH,   # A13: the operator console's skills, never sent through the Executive
              find_object.FIND, find_object.PURSUE)   # B4: the agent console's (the Executive learns them in B7)


@dataclasses.dataclass(frozen=True)
class Row:
    profile: str
    robot: str
    skill: str
    bound_s: float | None
    timeout_s: float | None
    verdict: str
    note: str


def seconds_of(value):
    """A catalog timeout_s as skill_timeouts gives it (a number, 'default <n>', None, '<expr>'): seconds or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.startswith("default "):
        try:
            return float(value[len("default "):])
        except ValueError:
            return None
    return None


def catalog_timeouts(text):
    """skill -> timeout_s seconds (None: not a number) of a catalog.py source."""
    return {name: seconds_of(value) for name, value in cd.skill_timeouts(text).items()}


def env_of(root, profile, robot_id):
    body = load_body(Path(root) / "robots", robot_id, profile)
    return base.SkillEnv(robot_id=robot_id, body=body, profile=profile, root=Path(root))


def _stand_in_place(env, view):
    """view with a place PROBE taught for this robot on its pose sensor: in memory only, never written."""
    pose = env.sensor(navigate.POSE)
    if pose is None:
        raise base.StepFailure("not_ready", f"the body has no {navigate.POSE} sensor")
    place = teach_model.PlaceTeach(
        profile=env.profile, evidence="emulated" if env.profile == "laptop" else "observed",
        taught_at="timeouts_check stand-in", sensor=pose[0], topic=pose[1], frame_id="map",
        pose={"x": 0.0, "y": 0.0, "yaw": 0.0}, epoch=0, map={"id": PROBE, "path": PROBE, "sha256": "0" * 64})
    places = {**view.teach.places, PROBE: {env.robot_id: place}}
    return dataclasses.replace(view, teach=view.teach.model_copy(update={"places": places}))


def _stand_in_area(env, view, runs_dir):
    """(env, view) with an area PROBE taught for this robot on its camera, in a stand-in camera pose epoch that a
    temporary runs_dir holds: the arena file and the repo's runs/ are never written (the plan's time does not depend
    on the polygon or the epoch)."""
    camera = env.sensor("camera")
    if camera is None:
        raise base.StepFailure("not_ready", "the body has no camera with a known topic and type")
    camera_pose.restore(runs_dir, env.profile, env.robot_id, STAND_IN_EPOCH, "timeouts_check stand-in")
    area = teach_model.AreaTeach(
        profile=env.profile, evidence="emulated" if env.profile == "laptop" else "observed",
        taught_at="timeouts_check stand-in", sensor=camera[0], topic=camera[1],
        image={"width": 2, "height": 2, "path": PROBE, "sha256": "0" * 64},
        polygon_px=((0, 0), (1, 0), (1, 1)), camera_epoch=STAND_IN_EPOCH)
    areas = {**view.teach.areas, PROBE: {env.robot_id: area}}
    return (dataclasses.replace(env, runs_dir=runs_dir),
            dataclasses.replace(view, teach=view.teach.model_copy(update={"areas": areas})))


def skill_bound(env, view, name):
    """(the worst-case elapsed seconds of one attempt of skill name, how it was bounded); StepFailure when the
    skill cannot run on this body and profile."""
    if name == "map_area":
        policy = view.perception.map_area
        if policy is None or not policy.areas:
            raise base.StepFailure("not_ready", f"arena.{env.profile}.yaml has no perception.map_area areas")
        bounds = {area: map_area.elapsed_bound(env, view, area) for area in sorted(policy.areas)}
        worst = max(bounds, key=bounds.get)
        return bounds[worst], (f"area {worst}: time_budget_s {policy.time_budget_s:g} + the longest tail + the "
                               f"final save")
    if name in ("pick_object", "place_object"):
        return pickplace.elapsed_bound(env, view, name), "every plan of one attempt, each loop at its most"
    if name in (find_object.FIND, find_object.PURSUE):
        return find_object.elapsed_bound(env, view, name), "mission.time_budget_s (policy) + the final stop"
    if name in AGENT_ONLY:
        return seek.elapsed_bound(env, view, name), "every look plan of one attempt, each loop at its most"
    skill, note = registry.SKILLS[name], "A4 formula"
    if name == "navigate_to":
        view, note = _stand_in_place(env, view), note + " on a stand-in place"
    with tempfile.TemporaryDirectory(prefix="timeouts_check.") as runs_dir:
        if name in CAMERA_SKILLS:
            (env, view), note = _stand_in_area(env, view, Path(runs_dir)), note + " on a stand-in area"
        run = base.Run(env, dict(PROBE_PARAMS[name]), "timeouts_check", "timeouts_check", view, None, None)
        plan = skill.plan(run, "template", "timeouts_check: the elapsed bound of the template plan")
    return base.elapsed_bound(plan, skill.attempt_budget), f"{note}, attempt_budget {skill.attempt_budget}"


def _row(profile, robot_id, env, view, name, timeouts):
    if name not in timeouts and name in AGENT_ONLY:
        try:
            bound, note = skill_bound(env, view, name)
        except base.StepFailure as failure:
            return Row(profile, robot_id, name, None, None, NOT_CHECKED, f"{failure.code}: {failure.message}")
        who = "B4 agent console; the Executive learns it in B7" if name in (find_object.FIND, find_object.PURSUE)             else "A13 operator console, never the Executive"
        return Row(profile, robot_id, name, bound, None, NOT_IN_CATALOG, f"agent only ({who}): {note}")
    if name not in timeouts:
        return Row(profile, robot_id, name, None, None, FAIL, "served, but not in the catalog")
    timeout = seconds_of(timeouts[name])
    try:
        bound, note = skill_bound(env, view, name)
    except base.StepFailure as failure:
        return Row(profile, robot_id, name, None, timeout, NOT_CHECKED, f"{failure.code}: {failure.message}")
    if timeout is None:
        return Row(profile, robot_id, name, bound, None, NOT_CHECKED, "the catalog's timeout_s is not a number")
    return Row(profile, robot_id, name, bound, timeout, PASS if timeout >= bound else FAIL, note)


def _profile_rows(root, profile, timeouts):
    def unchecked(note, robot="-"):
        return [Row(profile, robot, "-", None, None, NOT_CHECKED, note)]

    fleet_file, arena_file = root / f"fleet.{profile}.yaml", root / "arena" / f"arena.{profile}.yaml"
    if not fleet_file.is_file():
        return unchecked(f"{fleet_file.name} is missing")
    if not arena_file.is_file():
        return unchecked(f"arena/{arena_file.name} is missing: no arena to bound the skills on")
    try:
        data = load_fleet(fleet_file)
    except FleetError as exc:
        return unchecked(f"{fleet_file.name}: {exc}")
    problems = validate_fleet(data, profile)
    if problems:
        return unchecked(f"{fleet_file.name}: {problems[0]}")
    rows = []
    for robot in data["robots"]:
        rid = robot["id"]
        try:
            env = env_of(root, profile, rid)
        except BodyLoadError as exc:
            rows += unchecked(f"body: {exc}", rid)
            continue
        try:
            view = env.view()
        except teach_model.ArenaDataError as exc:
            return unchecked(f"arena/{arena_file.name}: {exc}")
        served = sorted(registry.served_names(env.body))
        rows += [_row(profile, rid, env, view, name, timeouts) for name in served]
    return rows


def check(root, profiles, timeouts):
    """The rows of every profile: one per served skill of every robot (or one NOT CHECKED row and why)."""
    return [row for profile in profiles for row in _profile_rows(Path(root), profile, timeouts)]


def _num(value):
    return "-" if value is None else f"{value:.1f}"


def table(rows):
    lines = [f"{'profile':<8} {'robot':<11} {'skill':<15} {'bound_s':>8} {'timeout_s':>9}  {'verdict':<14}  note"]
    lines += [f"{r.profile:<8} {r.robot:<11} {r.skill:<15} {_num(r.bound_s):>8} {_num(r.timeout_s):>9}  "
              f"{r.verdict:<14}  {r.note}" for r in rows]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="timeouts_check", description=__doc__.split("\n")[0])
    parser.add_argument("--profile", action="append", choices=PROFILES, help="a profile to check (repeat; "
                                                                             "default: both)")
    parser.add_argument("--catalog", help="a catalog.py copy to check instead of the pinned commit's")
    parser.add_argument("--commit", help="the Hive commit (default: scripts/pins.sh HIVE_COMMIT)")
    parser.add_argument("--hive-repo", help="the Hive checkout the commit is read from (default: scripts/pins.sh "
                                            "HIVE)")
    parser.add_argument("--root", default=str(ROOT), help="the agent repo (fleet files, robots/, arena/)")
    args = parser.parse_args(argv)
    if args.catalog:
        text, label = Path(args.catalog).read_text(encoding="utf-8"), f"copy {args.catalog}"
    else:
        try:
            src = cd.pinned_source(args.commit, args.hive_repo)
        except cd.SourceError as exc:
            print(f"timeouts_check: {exc}", file=sys.stderr)
            return 2
        text, label = src.read(cd.CATALOG), f"{src.label} {cd.CATALOG}"
        if text is None:
            print(f"timeouts_check: {cd.CATALOG} is not in {src.label}", file=sys.stderr)
            return 2
    rows = check(args.root, args.profile or list(PROFILES), catalog_timeouts(text))
    print(f"timeouts_check: catalog {label}")
    print(table(rows))
    bad = [r for r in rows if r.verdict not in (PASS, NOT_IN_CATALOG)]
    if rows and not bad:
        agent_only = sum(r.verdict == NOT_IN_CATALOG for r in rows)
        print(f"timeouts_check: PASS ({len(rows)} served skills"
              + (f", {agent_only} of them agent only, not in the catalog)" if agent_only else ")"))
        return 0
    counts = ", ".join(f"{sum(r.verdict == v for r in bad)} {v}" for v in (FAIL, NOT_CHECKED)
                       if any(r.verdict == v for r in bad))
    print(f"timeouts_check: FAIL ({counts} of {len(rows)} rows)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
