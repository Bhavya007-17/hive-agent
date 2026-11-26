"""A9: the fleet report an agent fleet adds to its /hive/fleet_control status reply.

The shape is the Executive's (hive docs/instance-agent-contract.md "Fleet report", backend/hive_exec/fleet_report.py
at the pinned commit):

    fleet         {schema hive.fleet-report.v1, kind hive_agent, profile, evidence, agent_commit}: the supervisor's
    capabilities  per robot, {schema hive.capabilities.v1, skills: {skill: {ready, code, reason}}, areas, routes,
                  places, map_areas, place_locations}: the instance's

skills are the body's skills this core implements: never one the body does not serve. A skill that is not ready
carries the acceptance code and reason any goal of it would get now, whatever its params: acceptance.readiness over
the cached health snapshot and the skill's param-free precheck (never MCP). The id lists are what the served skills
can run on now (each skill's report); place_locations stays empty until place_object exists (A11).
evidence follows the profile: the laptop's cars are emulated, the desktop's are real."""
from . import acceptance

FLEET_SCHEMA = "hive.fleet-report.v1"
CAPABILITIES_SCHEMA = "hive.capabilities.v1"
AGENT_KIND = "hive_agent"
EVIDENCE = {"laptop": "emulated", "desktop": "real"}
REPORT_LISTS = ("areas", "routes", "places", "map_areas", "place_locations")
TEXT_MAX_CHARS = 80     # the Executive's FLEET_TEXT_MAX_CHARS: a longer fleet text would be cut there
REASON_MAX_CHARS = 160  # the Executive's REASON_MAX_CHARS
UNREACHABLE = "unreachable"


def fleet_block(profile, agent_commit):
    """The fleet block; ValueError for a profile without a known evidence class or an unusable commit text."""
    if profile not in EVIDENCE:
        raise ValueError(f"profile must be one of {', '.join(EVIDENCE)}, got {profile!r}")
    if not isinstance(agent_commit, str) or not agent_commit.strip() or len(agent_commit) > TEXT_MAX_CHARS:
        raise ValueError(f"agent_commit must be a commit text of 1-{TEXT_MAX_CHARS} characters, got {agent_commit!r}")
    return {"schema": FLEET_SCHEMA, "kind": AGENT_KIND, "profile": profile, "evidence": EVIDENCE[profile],
            "agent_commit": agent_commit}


def capabilities(served, *, catalog, health):
    """The capabilities block of one instance: served skill names, its Catalog, its cached HealthView."""
    skills, lists = {}, {key: set() for key in REPORT_LISTS}
    for name in sorted(served):
        problem, ids = catalog.report(name, health)
        rejection = acceptance.readiness(name, catalog=catalog, health=health, precheck=problem)
        skills[name] = _entry(rejection)
        for key, values in ids.items():
            if key in lists:
                lists[key].update(values)
    lists["place_locations"] = set()  # A11: place_object
    return {"schema": CAPABILITIES_SCHEMA, "skills": skills, **{key: sorted(lists[key]) for key in REPORT_LISTS}}


def unreachable(last, reason):
    """The block of a robot whose instance did not answer: it offers nothing. The skills it last reported stay listed,
    each not ready with code unreachable; one that never answered lists none."""
    skills = last.get("skills") if isinstance(last, dict) else None
    reason = str(reason)[:REASON_MAX_CHARS]
    return {"schema": CAPABILITIES_SCHEMA,
            "skills": {name: {"ready": False, "code": UNREACHABLE, "reason": reason}
                       for name in sorted(skills or {}) if isinstance(name, str)},
            **{key: [] for key in REPORT_LISTS}}


def _entry(rejection):
    if rejection is None:
        return {"ready": True, "code": None, "reason": None}
    return {"ready": False, "code": rejection.code, "reason": rejection.message[:REASON_MAX_CHARS]}
