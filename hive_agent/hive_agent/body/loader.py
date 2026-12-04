"""Loading one robot body: its files per profile, the checks on the overlaid body, its digest.

    from hive_agent.body import load_body, BodyLoadError
    lb = load_body(robots_dir, robot_id, "laptop" | "desktop")       # raises BodyLoadError

robots/ holds up to four files per robot (schema.py has the format):

    <id>.yaml             hive.body.v1            classes declared / inferred / unknown / policy (B0)
    <id>.measured.yaml    hive.body-measured.v1   classes measured / observed: the real car's, desktop only; win
                                                  over the body file
    <id>.emulated.yaml    hive.body-emulated.v1   class emulated: fills only facts still unknown
    <id>.self.yaml        hive.body-self.v1       B0, class self_measured, written only by calibration code on one
                                                  profile's machine (gitignored, like its raw data under runs/calib/):
                                                  physical response values only; wins over every other file

laptop  = body + emulated (fills only unknown facts; an emulated value for a fact that is known in the body is
          refused) + self (profile laptop; overrides). B1: the measured overlay is validated and then left out: its
          values were seen on (or measured with) the real car, and the laptop's car is the emulator, which runs on the
          body file and its own emulated values (a real sensor it does not emulate stays unknown there).
desktop = body + measured + self (profile desktop; overrides). The emulated overlay is never applied; it is opened
          only to judge, and only when a required fact (a skill's requires, a listed primitive's binding) is unknown:
          when the emulated overlay has a value for it, the body is refused, because on the desktop it would need an
          emulated value.
A self overlay of the other profile is validated and then left out (a laptop's self-measurement read emulated
sensors). The loader checks a self_measured fact's fields, not that its raw data still exists (scripts/body_lint.py
does). A policy fact of the body file must name a key of arena/policy.yaml (hive_agent.policy) holding the same
value; the policy file is read from the robots dir's parent only when the body has a policy fact.
The overlaid body must then pass the sanity checks of its values, and every listed primitive needs its binding
(schema.PRIMITIVE_BINDINGS) on it. The digest is the sha256 of normalized_yaml, the overlaid model dumped as YAML
with sorted keys: the same files give the same digest, any changed value a different one.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml

from .. import policy as policy_file
from . import schema
from .strict_yaml import StrictYamlError, load_yaml_strict

PROFILES = schema.SELF_PROFILES
SUFFIXES = MappingProxyType({"body": ".yaml", "measured": ".measured.yaml", "emulated": ".emulated.yaml",
                             "self": ".self.yaml"})


class BodyLoadError(Exception):
    """A body that must not be used. str() says why; problems holds (file or stage label, problem) pairs."""

    def __init__(self, message, problems=()):
        super().__init__(message)
        self.problems = tuple(problems)


def file_name(robot_id, kind):
    return f"{robot_id}{SUFFIXES[kind]}"


def _refuse(robot_id, problems):
    joined = "; ".join(f"{label}: {text}" for label, text in problems)
    raise BodyLoadError(f"robot {robot_id!r}: the body does not load ({len(problems)} problems): {joined}", problems)


def read_file(robots_dir, robot_id, kind):
    """One parsed file (strict YAML), None when an overlay does not exist. Raises BodyLoadError."""
    path = Path(robots_dir) / file_name(robot_id, kind)
    if kind != "body" and not path.exists():
        return None
    try:
        data = load_yaml_strict(path)
    except StrictYamlError as exc:
        _refuse(robot_id, [(path.name, str(exc))])
    if kind != "body" and data is None:
        _refuse(robot_id, [(path.name, f"{path.name} is empty; fill it or delete it (an absent overlay means none)")])
    return data


def _validated(robots_dir, robot_id, kind):
    """(model or None, [(label, problem)]) of one file; None without problems when an overlay is absent."""
    data = read_file(robots_dir, robot_id, kind)
    if data is None:
        return None, []
    model, problems = schema.validate_file(data, kind, robot_id)
    return model, [(file_name(robot_id, kind), p) for p in problems]


def _feature_problems(robot_id, base, overlays):
    present = set(schema.features(base))
    return [
        (file_name(robot_id, kind), f"fact {key!r}: {file_name(robot_id, 'body')} has no {schema.feature_of(key)}; "
                                    "an overlay only fills facts of the body")
        for kind, facts in overlays.items() for key in facts
        if schema.feature_of(key) is not None and schema.feature_of(key) not in present
    ]


def apply_facts(body, facts):
    """(a new Body with facts (key -> Fact) put in place, problems). body is not changed."""
    if not facts:
        return body, []
    data = body.model_dump(by_alias=True)
    for key, fact in facts.items():
        *parents, last = schema.fact_path(data, key)
        node = data
        for part in parents:
            node = node[part]
        node[last] = fact.model_dump(by_alias=True)
    return schema.validate_overlaid(data)


def _shadowing_problems(robot_id, merged, overlays):
    """The emulated overlay may only fill facts that are unknown after the body file (on the laptop, where the
    measured overlay is not applied, B1)."""
    facts = schema.flatten(merged)
    return [
        (file_name(robot_id, "emulated"),
         f"fact {key!r}: the emulated overlay may only fill a fact that is unknown, but it is "
         f"{facts[key].evidence_class} in {file_name(robot_id, 'body')}")
        for key in overlays.get("emulated", {}) if facts[key].known
    ]


def _desktop_problems(robots_dir, robot_id, merged):
    """On the desktop: refused when the emulated overlay has a value for a required fact that is unknown."""
    facts, required = schema.flatten(merged), schema.required_facts(merged)
    unknown = [key for key in required if not facts[key].known]
    if not unknown:
        return []
    model, problems = _validated(robots_dir, robot_id, "emulated")
    if problems or model is None:
        return problems
    offered = schema.overlay_facts(model)
    needed = [key for key in unknown if key in offered]
    if not needed:
        return []
    by = "; ".join(f"{key} by {', '.join(required[key])}" for key in needed)
    files = (f"{file_name(robot_id, 'body')}, {file_name(robot_id, 'measured')} and "
             f"{file_name(robot_id, 'self')}")
    return [(f"{robot_id} (desktop)",
             f"the desktop never takes an emulated value, and this body would need an emulated value: "
             f"{', '.join(needed)} (required: {by}; unknown in {files}); let the robot measure it (calibration "
             f"writes {file_name(robot_id, 'self')}) or drop what requires it")]


def _resolved_problems(merged):
    values = {key: fact.value for key, fact in schema.flatten(merged).items()}
    return schema.sanity_problems(values) + schema.binding_problems(merged)


def _policy_problems(robots_dir, robot_id, base):
    """B0: each policy fact of the body file names a key of arena/policy.yaml that holds the same value. The policy
    file is read only when there is such a fact."""
    facts = {key: fact for key, fact in schema.flatten(base).items() if fact.evidence_class == "policy"}
    if not facts:
        return []
    label, path = file_name(robot_id, "body"), policy_file.policy_path(Path(robots_dir).parent)
    try:
        policy = policy_file.load_policy(path)
    except policy_file.PolicyError as exc:
        return [(label, f"policy facts ({', '.join(facts)}) need arena/policy.yaml: {exc}")]
    problems = []
    for key, fact in facts.items():
        name = fact.evidence.key
        if name not in policy:
            problems.append((label, f"fact {key!r}: policy key {name!r} is not in arena/policy.yaml"))
        elif fact.value != policy.value(name):
            problems.append((label, f"fact {key!r}: value {fact.value!r} but arena/policy.yaml {name} is "
                                    f"{policy.value(name)!r}"))
    return problems


def load_body(robots_dir, robot_id, profile, with_self=True):
    """The LoadedBody of robots_dir/<robot_id>.yaml and its overlays on a profile. Raises BodyLoadError.
    with_self False (B3): without robots/<id>.self.yaml, the body a calibration measures (its digest is the
    body_digest a self overlay records)."""
    if profile not in PROFILES:
        raise BodyLoadError(f"profile must be one of laptop, desktop, got {profile!r}")
    if not (isinstance(robot_id, str) and schema._ROBOT_ID_RE.fullmatch(robot_id)):
        raise BodyLoadError(f"robot id must match ^{schema.ROBOT_ID_PATTERN}$, got {robot_id!r}")
    kinds = ("body", "measured", "emulated", "self") if profile == "laptop" else ("body", "measured", "self")
    kinds = kinds if with_self else kinds[:-1]
    models, problems = {}, []
    for kind in kinds:
        try:
            models[kind], found = _validated(robots_dir, robot_id, kind)
        except BodyLoadError as exc:
            models[kind], found = None, list(exc.problems)
        problems += found
    if problems:
        _refuse(robot_id, problems)
    if models.get("self") is not None and models["self"].profile != profile:
        models["self"] = None  # measured on the other profile's machine: never applied here
    overlays = {kind: schema.overlay_facts(models[kind]) for kind in kinds[1:] if models[kind] is not None}
    problems = _feature_problems(robot_id, models["body"], overlays) + _policy_problems(robots_dir, robot_id,
                                                                                         models["body"])
    if problems:
        _refuse(robot_id, problems)
    # B1: the real car's measured / observed values apply where the real car is, never to the emulator
    merged, found = apply_facts(models["body"], overlays.get("measured", {}) if profile == "desktop" else {})
    problems = [(f"{robot_id} (resolved)", p) for p in found]
    if not problems and profile == "laptop":
        problems = _shadowing_problems(robot_id, merged, overlays)
        if not problems:
            merged, found = apply_facts(merged, overlays.get("emulated", {}))
            problems = [(f"{robot_id} (resolved)", p) for p in found]
    if not problems:
        merged, found = apply_facts(merged, overlays.get("self", {}))  # B0: self_measured wins over every file
        problems = [(f"{robot_id} (resolved)", p) for p in found]
    if not problems and profile == "desktop":
        problems = _desktop_problems(robots_dir, robot_id, merged)
    problems = problems or [(f"{robot_id} (resolved)", p) for p in _resolved_problems(merged)]
    if problems:
        _refuse(robot_id, problems)
    return _loaded(robot_id, profile, merged)


def tracked_by(robots_dir, robot_id):
    """The ids of the robots whose body file names robot_id as its localization observer (A10), sorted: robot_id is
    then an observer and reads /hive/observer_lease with its health. A body file that does not validate names
    nobody: its peer localizer cannot start (scripts/track_params.py loads the tracked body)."""
    robots_dir = Path(robots_dir)
    if not robots_dir.is_dir():
        return ()
    out = []
    for path in sorted(robots_dir.glob("*.yaml")):
        rid = path.name[: -len(SUFFIXES["body"])]
        if rid == robot_id or not schema._ROBOT_ID_RE.fullmatch(rid):  # an overlay (<id>.<kind>.yaml) has a dot
            continue
        try:
            model, problems = _validated(robots_dir, rid, "body")
        except BodyLoadError:
            continue
        if model is not None and not problems and model.localization.observer == robot_id:
            out.append(rid)
    return tuple(out)


def normalized_yaml(model):
    """The text the digest is the sha256 of: the model dumped by alias in JSON mode, sorted keys, block style."""
    return yaml.safe_dump(model.model_dump(by_alias=True, mode="json"), sort_keys=True, default_flow_style=False,
                          allow_unicode=True, width=4096)


def _loaded(robot_id, profile, model):
    text = normalized_yaml(model)
    facts = schema.flatten(model)
    return LoadedBody(
        robot_id=robot_id,
        profile=profile,
        digest=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        model=model,
        facts=MappingProxyType(facts),
        primitives=tuple(model.primitives),
        skills=MappingProxyType({name: tuple(skill.requires) for name, skill in model.skills.items()}),
        parked_at=facts["places.parked_at"].value,
        safety=MappingProxyType({"v_max_mps": model.safety.v_max_mps, "w_max_radps": model.safety.w_max_radps}),
        kind=model.agenticros.kind,
        normalized_yaml=text,
    )


@dataclass(frozen=True)
class LoadedBody:
    """A validated, overlaid body. facts: flat key -> Fact (fact.value, fact.evidence_class, fact.known)."""

    robot_id: str
    profile: str
    digest: str
    model: schema.Body
    facts: Mapping[str, schema.Fact]
    primitives: tuple[str, ...]
    skills: Mapping[str, tuple[str, ...]]
    parked_at: str | None
    safety: Mapping[str, float]
    kind: str
    normalized_yaml: str

    @property
    def localization(self):
        return self.model.localization.method

    @property
    def observer(self):
        """The robot_id whose lidar tracks this body (localization tracked), else None."""
        return self.model.localization.observer

    @property
    def verification_sources(self):
        """A11: the (robot_id, sensor kind) pairs a peer session reads for this body, in file order; () for none."""
        return tuple((source.robot, source.sensor) for source in self.model.verification_sources or ())

    def pose_sensors(self):
        """(id, kind, topic, type, rate_hz) of each pose pseudo-sensor the localization method gives."""
        return schema.POSE_SENSORS[self.localization]

    def unknown_requirements(self, skill):
        """The fact keys a skill requires whose class is unknown (empty: all known). KeyError for no such skill."""
        return tuple(key for key in self.skills[skill] if key in self.facts and not self.facts[key].known)

    def summary(self):
        """A JSON-safe description of the body (the instance's self-model)."""
        counts = {cls: 0 for cls in schema.EVIDENCE_CLASSES}
        for fact in self.facts.values():
            counts[fact.evidence_class] += 1
        return {
            "robot_id": self.robot_id,
            "profile": self.profile,
            "digest": self.digest,
            "morphology": self.model.morphology,
            "sensors": [{"id": item.id, "kind": item.kind} for item in self.model.sensors],
            "actuators": [{"id": item.id, "kind": item.kind} for item in self.model.actuators],
            "primitives": list(self.primitives),
            "skills": {name: {"requires": list(requires), "unknown": list(self.unknown_requirements(name))}
                       for name, requires in self.skills.items()},
            "evidence": counts,
            "parked_at": self.parked_at,
            "safety": dict(self.safety),
        }
