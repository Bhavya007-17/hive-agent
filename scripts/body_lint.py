#!/usr/bin/env python3
"""Body lint: every robot body against the facts extracted from its car's code, then the gap report.

    python3 scripts/body_lint.py [--root DIR] [--profile laptop|desktop] [--gaps-only] [robot_id ...]

Default: every robot of fleet.<profile>.yaml; the profile comes from --profile, else HIVE_FLEET (environment),
else the HIVE_FLEET= line of <root>/.env (scripts/fleet.py resolve_profile; never guessed).

Per robot it reads robots/<id>.yaml (and its overlays) raw, loads the body on the profile (hive_agent.body
load_body: a body that does not load is a FAIL), and loads the knowledge index knowledge/index/<id>.json through
hive_agent.knowledge.index.load_index (a refused index - missing, malformed, stale against the fleet file's
`repos` pins - is a FAIL; the lint re-checks the pins itself, so a stale index is never used). Checks:

  declared, cites a repo of the robot (fleet `repos`, car or dependency)
      the body's commit of that source equals the fleet pin, and the extracted facts of that repo and path whose
      lines intersect the cited range hold the value: same type (an int is a float, a bool is never a number),
      floats equal within rel 1e-9, ROS names compared absolute (relative `n` is `/n`; launch namespaces are not
      applied), topic / service names also read from the fact keys ros.<node>.<sub|pub|srv|client>.<name>.*,
      every element of a list matched. Otherwise FAIL: "body says X, <path>:<line> declares Y", "declared claim
      rests on an inferred/unresolved code fact" (only inferred / unresolved facts inside the cited lines), or
      "no extracted fact".
  declared, cites another source (Hive): scripts/body.py's citation check (verify_citations); broken = FAIL, else
      a gap "declared from <source>, not the car's code".
  observed: knowledge/observed/<id>.json exists, is an observed capture and lists the value (topics, services,
      nodes, a topic's type); measured: robots/<id>.measured.yaml holds it; emulated: robots/<id>.emulated.yaml
      holds it, and on the desktop an emulated value is a FAIL. B0: self_measured: robots/<id>.self.yaml holds it
      and its raw data (evidence data, under runs/calib/) exists; policy: arena/policy.yaml holds its key with the
      same value.
  topics: every body topic and service (sensor / gripper topics, drive cmd_topic and debug_topics, lidar services)
      is named by an extracted fact, or listed in knowledge/emulated/<id>.json (laptop) or
      knowledge/observed/<id>.json (desktop).

The gap report follows the checks (alone with --gaps-only; the verdict line is always printed):
  unknown blocks <skill / primitive>: <key>     required facts (schema.required_facts) unknown in the desktop view
                                                (body + measured overlay, never the emulated one)
  claim without car-code evidence: ...          declared from a non-car source; inferred without a code fact
                                                named in its note (by key, or by <file>:<line> holding it)
  code fact the body ignores: <key> = <value> (<path>:<lines>)
                                                declared / inferred facts no body fact matched or names: every
                                                one of a car repo; of a dependency only the files the car's launch
                                                files reach (includes, launched executables), the rest as a count
  unknown, measured in B3|B5: <key>             B1: facts still unknown in the desktop view (with the laptop's
                                                emulated value), with the phase that measures each
                                                (MEASURING_PHASE)
  waits on D0: ...                              facts resting on a dependency (its commit on the car is unknown),
                                                notes that say CONFLICT or Phase D0 (neither once the desktop view
                                                holds an observed or measured value for the fact)
  index: ...                                    the index's own gaps

Last line `BODY LINT: OK (<n> robots, <g> gaps)` or `BODY LINT: FAIL (<n> problems)`.
Car code is never imported, built or run here: only the index's facts are read.
Exit status: 0 ok, 1 a problem or refused, 2 usage error.
"""
import argparse
import inspect
import json
import math
import os
import posixpath
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import body as bodyfiles  # puts hive_agent on sys.path
import fleet
from hive_agent import policy as policy_file
from hive_agent.body import BodyLoadError, load_body as load_agent_body, loader as body_loader, schema

INDEX_SCHEMA = "hive.knowledge-index.v1"
MANIFEST_SCHEMA = "hive.interface.v1"
FACT_CLASSES = ("declared", "inferred", "unresolved")
FACT_METHODS = ("ast", "xml", "regex", "yaml")

TOPIC_KEYS = ("drive.cmd_topic", "drive.debug_topics", "lidar.topic", "camera.topic", "gripper.topic", "depth.topic",
              "depth.info_topic", "depth.registered_topic", "depth.registered_info_topic")
SERVICE_KEYS = ("lidar.services",)
NODE_KEYS = ("drive.bridge_node", "lidar.node", "camera.node", "gripper.node", "depth.node")
TYPE_TOPIC = {"drive.cmd_type": "drive.cmd_topic", "lidar.type": "lidar.topic", "camera.type": "camera.topic",
              "gripper.type": "gripper.topic", "depth.type": "depth.topic"}
TOPIC_KINDS, SERVICE_KINDS = ("sub", "pub"), ("srv", "client")

_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_SUFFIX_RE = re.compile(r"@[0-9]+$")
_INTERFACE_KEY_RE = re.compile(r"ros\.[^.]+\.(?P<kind>sub|pub|srv|client|action)\.(?P<name>[^.]+)\..+")
_PKG_KEY_RE = re.compile(r"pkg\.[^.]+\.name")
_CMAKE_EXE_RE = re.compile(r"cmake\.[^.]+\.executable\.(?P<exe>[^.]+)")
_ENTRY_RE = re.compile(r"entry\.(?P<pkg>[^.]+)\.(?P<exe>[^.]+)")
_LAUNCH_NODE_RE = re.compile(r"launch\..+?\.node\.(?P<id>[^.]+)\.(?P<field>package|executable|name|disabled)")
_ROS_NODE_NAME_RE = re.compile(r"ros\.[^.]+\.name")
_LAUNCH_INCLUDE_RE = re.compile(r"launch\..+?\.include\.(?P<target>.+?)\.(?P<field>package|file|disabled)")
_NAMESPACE_RE = re.compile(r"launch\..+?\.node\.[^.]+\.namespace")
_NOTE_REF_RE = re.compile(
    r"(?P<file>[A-Za-z0-9_][A-Za-z0-9_./-]*\.[A-Za-z0-9]+)?:(?P<a>[1-9][0-9]*)(?:-(?P<b>[1-9][0-9]*))?(?![0-9])")
_D0_RE = re.compile(r"CONFLICT|Phase D0")
# B1: the phase that measures a fact still unknown on the desktop. B3, self-calibration (a mission, preamble rule 9):
# the physical response a car's own or a peer's sensor measures (schema.SELF_MEASURED_KEYS) and the drive's PWM
# response; B5: every other unknown. B1's reading of the plan: no B3 / B5 phase text is filed yet.
# B3 (filed): what scripts/calibrate.py measures (hive_agent.calib.overlay.REQUIRED_KEYS); every other unknown is B5's
# (footprint, the lidar mount, the per-wheel gains, pwm_start / pwm_dead / top_speed_mps: not measured by B3).
from hive_agent.calib.overlay import MEASURED_KEYS as B3_KEYS  # noqa: E402


def measuring_phase(key):
    return "B3" if key in B3_KEYS else "B5"


NOTE_CHARS = 160


# ------------------------------------------------------------------- the knowledge index (Phase A3, W1)


def load_index(root, robot_id, profile):
    """hive_agent.knowledge.index.load_index, imported on first use (tests replace this function)."""
    from hive_agent.knowledge.index import load_index as _load_index
    return _load_index(root, robot_id, profile)


def fleet_repos(root, profile, robot_id):
    """hive_agent.knowledge.index.fleet_repos, imported on first use (tests replace this function)."""
    from hive_agent.knowledge.index import fleet_repos as _fleet_repos
    return _fleet_repos(root, profile, robot_id)


@dataclass(frozen=True)
class CodeFact:
    """One fact of the index (contract `Fact`); value lists are tuples."""

    key: str
    value: object
    cls: str
    repo: str
    commit: str
    path: str
    start: int
    end: int
    note: str | None

    @property
    def base_key(self):
        """The key without the `@<line>` suffix the index gives repeated keys."""
        return _SUFFIX_RE.sub("", self.key)

    @property
    def ident(self):
        return (self.repo, self.key)

    def where(self):
        return f"{self.path}:{self.start}" if self.start == self.end else f"{self.path}:{self.start}-{self.end}"


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _fact_value_problem(value):
    if value is None or isinstance(value, (bool, str)) or _is_int(value):
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else f"value {value!r} is not finite"
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return None
    return f"value must be str, int, float, bool, list[str] or null, got {type(value).__name__}"


def _fact_problems(raw, repo_names):
    if not isinstance(raw, dict):
        return [f"must be a mapping, got {type(raw).__name__}"]
    problems = [f"missing {name!r}" for name in ("key", "value", "class", "source") if name not in raw]
    if problems:
        return problems
    source = raw["source"]
    if not (isinstance(raw["key"], str) and raw["key"]):
        problems.append("key must be a non-empty string")
    if raw["class"] not in FACT_CLASSES:
        problems.append(f"class must be one of {', '.join(FACT_CLASSES)}, got {raw['class']!r}")
    value_problem = _fact_value_problem(raw["value"])
    problems += [value_problem] if value_problem else []
    if (raw["value"] is None) != (raw["class"] == "unresolved"):
        problems.append(f"value null iff class unresolved, got value {raw['value']!r} with class {raw['class']!r}")
    if raw["class"] in ("inferred", "unresolved") and not (isinstance(raw.get("note"), str) and raw["note"].strip()):
        problems.append(f"a {raw['class']} fact needs a note")
    if not isinstance(source, dict):
        return problems + ["source must be a mapping"]
    if source.get("repo") not in repo_names:
        problems.append(f"source repo {source.get('repo')!r} is not a repo of the index")
    if not (isinstance(source.get("commit"), str) and _COMMIT_RE.fullmatch(source["commit"])):
        problems.append("source commit must be 40 lowercase hex digits")
    path = source.get("path")
    if not (isinstance(path, str) and path and not path.startswith("/") and ".." not in path.split("/")):
        problems.append(f"source path must be repo-relative, got {path!r}")
    start, end = source.get("line_start"), source.get("line_end")
    if not (_is_int(start) and _is_int(end) and 1 <= start <= end):
        problems.append(f"source lines must be 1 <= line_start <= line_end, got {start!r}-{end!r}")
    if source.get("method") not in FACT_METHODS:
        problems.append(f"source method must be one of {', '.join(FACT_METHODS)}, got {source.get('method')!r}")
    return problems


def _code_fact(raw):
    source, value = raw["source"], raw["value"]
    return CodeFact(key=raw["key"], value=tuple(value) if isinstance(value, list) else value, cls=raw["class"],
                    repo=source["repo"], commit=source["commit"], path=source["path"], start=source["line_start"],
                    end=source["line_end"], note=raw.get("note"))


def index_problems(doc, robot_id, repos, profile):
    """Problems that make an index unusable for robot_id: shape, robot, repos and fact commits against the pins."""
    if not isinstance(doc, dict) or doc.get("schema") != INDEX_SCHEMA:
        return [f"knowledge index refused: not a {INDEX_SCHEMA} document"]
    if doc.get("robot_id") != robot_id:
        return [f"knowledge index refused: it is the index of robot {doc.get('robot_id')!r}"]
    indexed = doc.get("repos")
    if not (isinstance(indexed, list) and all(isinstance(r, dict) and isinstance(r.get("name"), str)
                                              for r in indexed) and isinstance(doc.get("facts"), list)):
        return ["knowledge index refused: malformed: repos and facts must be lists of mappings"]
    pins = {r["name"]: r.get("commit") for r in repos}
    got = {r["name"]: r.get("commit") for r in indexed}
    fleet_file = f"fleet.{profile}.yaml"
    stale = [f"knowledge index is stale: repo {name} indexed at {got[name]}, {fleet_file} pins {pins[name]}"
             for name in sorted(set(pins) & set(got)) if got[name] != pins[name]]
    stale += [f"knowledge index is stale: repo {name} of {fleet_file} is not indexed" for name in sorted(set(pins) - set(got))]
    stale += [f"knowledge index is stale: repo {name} is indexed but not in {fleet_file}"
              for name in sorted(set(got) - set(pins))]
    if stale:
        return stale
    malformed = [f"fact {i} ({raw.get('key') if isinstance(raw, dict) else None!r}): {'; '.join(found)}"
                 for i, raw in enumerate(doc["facts"]) if (found := _fact_problems(raw, set(pins)))]
    if malformed:
        more = f" (+{len(malformed) - 3} more)" if len(malformed) > 3 else ""
        return [f"knowledge index refused: malformed: {'; '.join(malformed[:3])}{more}"]
    wrong = sorted({(raw["source"]["repo"], raw["source"]["commit"]) for raw in doc["facts"]
                    if raw["source"]["commit"] != pins[raw["source"]["repo"]]})
    return [f"knowledge index is stale: facts of {name} come from {commit}, {fleet_file} pins {pins[name]}"
            for name, commit in wrong]


def index_paths(doc, facts):
    """{repo: set of paths} the index knows: fact and chunk paths."""
    chunks = doc.get("chunks") if isinstance(doc.get("chunks"), list) else []
    pairs = [(f.repo, f.path) for f in facts] + [(c.get("repo"), c.get("path")) for c in chunks if isinstance(c, dict)]
    pairs = [(repo, path) for repo, path in pairs if isinstance(repo, str) and isinstance(path, str)]
    return {repo: frozenset(p for r, p in pairs if r == repo) for repo in {r for r, _ in pairs}}


# --------------------------------------------------------------------------------------- matching


def ros_name(name):
    """A ROS name made absolute: relative `n` is `/n` (no namespace is applied)."""
    text = name.strip()
    return text if text.startswith("/") else f"/{text}"


def compare(claim, code_value):
    """True equal, False same type but different, None different types (never a match).

    An int claim needs an int, a float claim any number (rel 1e-9, abs 1e-12), a bool claim a bool."""
    if isinstance(claim, bool) or isinstance(code_value, bool):
        return claim == code_value if isinstance(claim, bool) and isinstance(code_value, bool) else None
    if _is_int(claim):
        return claim == code_value if _is_int(code_value) else None
    if isinstance(claim, float):
        if isinstance(code_value, (int, float)):
            return math.isclose(claim, code_value, rel_tol=1e-9, abs_tol=1e-12)
        return None
    if isinstance(claim, str):
        return claim == code_value if isinstance(code_value, str) else None
    return None


def show(value):
    return json.dumps(list(value) if isinstance(value, tuple) else value, ensure_ascii=False)


def _short(note):
    text = " ".join(str(note).split())
    return text if len(text) <= NOTE_CHARS else text[:NOTE_CHARS - 3] + "..."


def _name_kinds(key):
    """The interface kinds whose key names can hold this body fact's value; None for a fact that is not a name."""
    if key in TOPIC_KEYS:
        return TOPIC_KINDS
    if key in SERVICE_KEYS:
        return SERVICE_KINDS
    return () if key in NODE_KEYS else None


def _interface_name(fact, kinds):
    match = _INTERFACE_KEY_RE.fullmatch(fact.base_key)
    return match["name"] if match and match["kind"] in kinds else None


def _candidates(key, facts):
    """(fact, value it offers, evidence class) of facts for a claim of body fact `key`: values, list elements and,
    for topic / service facts, the names in interface keys (read from the code even when the value is not)."""
    kinds = _name_kinds(key)
    out = []
    for fact in facts:
        values = fact.value if isinstance(fact.value, tuple) else (() if fact.value is None else (fact.value,))
        out += [(fact, value, fact.cls) for value in values]
        name = _interface_name(fact, kinds) if kinds else None
        if name is not None:
            out.append((fact, name, "inferred" if fact.cls == "inferred" else "declared"))
    return out


def _normal(key, value):
    return ros_name(value) if _name_kinds(key) is not None and isinstance(value, str) else value


def _range(start, end):
    return f"{start}" if start == end else f"{start}-{end}"


def claim_problems(key, value, path, start, end, facts):
    """(problems, idents of the facts that hold the claim) of one declared body fact citing path:start-end of a
    repo whose extracted facts are `facts`."""
    in_file = [f for f in facts if f.path == path]
    in_range = [f for f in in_file if f.start <= end and f.end >= start]
    cited = f"{path}:{_range(start, end)}"
    if not in_range:
        why = "" if in_file else " (the index has no facts for this file)"
        return [f"no extracted fact in {cited}{why}"], ()
    elements = value if isinstance(value, list) else [value]
    problems, used = [], []
    for element in elements:
        label = f"for {show(element)} of the list: " if isinstance(value, list) else ""
        claim = _normal(key, element)
        compared = [(f, v, cls, compare(claim, _normal(key, v))) for f, v, cls in _candidates(key, in_range)]
        declared = [(f, v, same) for f, v, cls, same in compared if cls == "declared" and same is not None]
        holding = [f for f, _, same in declared if same]
        if holding:
            used += [f.ident for f in holding]
            continue
        if declared:
            seen = dict.fromkeys(f"{f.where()} declares {show(v)} ({f.key})" for f, v, _ in declared)
            problems.append(f"body says {show(element)}, {', '.join(seen)}")
            continue
        weak = [f for f in in_range if start <= f.start and f.end <= end
                and (f.cls == "unresolved" or (f.cls == "inferred" and compare(claim, f.value) is not None))]
        if weak:
            listed = ", ".join(f"{f.key} = {show(f.value)} ({f.cls}) at {f.where()}" for f in weak)
            problems.append(f"{label}declared claim rests on an inferred/unresolved code fact: {listed}")
            continue
        there = ", ".join(dict.fromkeys(f.key for f in in_range))
        problems.append(f"{label}no extracted fact of the claim's type in {cited} (facts there: {there})")
    return problems, tuple(used)


def note_refs(note):
    """(file, first, last) line references of a note: `<file>:<a>[-<b>]`, and a bare `:<a>` after one (same file)."""
    refs, current = [], None
    text = note if isinstance(note, str) else ""
    for match in _NOTE_REF_RE.finditer(text):
        first = int(match["a"])
        last = int(match["b"]) if match["b"] else first
        if match["file"]:
            current = match["file"]
        elif current is None or not (match.start() == 0 or text[match.start() - 1].isspace()
                                     or text[match.start() - 1] in "(["):
            continue
        refs.append((current, first, last))
    return tuple(refs)


def _path_is(path, ref):
    return path == ref or path.endswith("/" + ref)


def note_uses(note, facts):
    """Idents of the facts a note names: by key, or by a <file>:<lines> reference that holds the fact's lines."""
    if not isinstance(note, str) or not note.strip():
        return ()
    refs = note_refs(note)
    return tuple(
        f.ident for f in facts
        if re.search(rf"(?<![\w.]){re.escape(f.base_key)}(?!\w)", note)
        or any(_path_is(f.path, ref) and first <= f.start and f.end <= last for ref, first, last in refs)
    )


# ---------------------------------------------------------------------------- manifests and overlays


def read_manifest(root, evidence, robot_id):
    """(document, None) of knowledge/<evidence>/<robot_id>.json, or (None, why it cannot be used)."""
    path = Path(root) / "knowledge" / evidence / f"{robot_id}.json"
    if not path.is_file():
        return None, "does not exist"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"cannot be read ({exc})"
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        return None, f"is not a {MANIFEST_SCHEMA} document"
    if doc.get("evidence") != evidence:
        return None, f"is an {doc.get('evidence')} capture (evidence {doc.get('evidence')!r}), not {evidence}"
    if doc.get("robot_id") != robot_id:
        return None, f"is the manifest of robot {doc.get('robot_id')!r}"
    return doc, None


def _entries(doc, part):
    items = doc.get(part) if isinstance(doc.get(part), list) else []
    return [item for item in items if isinstance(item, dict) and isinstance(item.get("name"), str)]


def manifest_names(doc, part):
    """Absolute names of a manifest's topics or services."""
    return frozenset(ros_name(item["name"]) for item in _entries(doc, part))


def _manifest_holds(doc, key, value, facts):
    """Whether a manifest lists an observed value: topics, services, nodes, a topic's type; other facts: True."""
    values = value if isinstance(value, list) else [value]
    if key in TOPIC_KEYS:
        return all(ros_name(v) in manifest_names(doc, "topics") for v in values)
    if key in SERVICE_KEYS:
        return all(ros_name(v) in manifest_names(doc, "services") for v in values)
    if key in NODE_KEYS:
        nodes = doc.get("nodes") if isinstance(doc.get("nodes"), list) else []
        return ros_name(value) in {ros_name(n) for n in nodes if isinstance(n, str)}
    if key in TYPE_TOPIC:
        topic = facts.get(TYPE_TOPIC[key])
        name = ros_name(topic.value) if topic is not None and isinstance(topic.value, str) else None
        return any(value in str(item.get("type", "")).split(" | ") for item in _entries(doc, "topics")
                   if name is None or ros_name(item["name"]) == name)
    return True


def _overlay_facts(root, robot_id, kind):
    loader = {"measured": bodyfiles.load_measured, "emulated": bodyfiles.load_emulated,
              "self": bodyfiles.load_self}[kind]
    try:
        return bodyfiles.file_facts(loader(Path(root) / "robots", robot_id)), None
    except bodyfiles.BodyError as exc:
        return {}, str(exc)


def _self_measured_problems(root, robot_id, pairs):
    """B0: a self_measured value is held by robots/<id>.self.yaml and its raw data still exists under the root."""
    held, error = _overlay_facts(root, robot_id, "self")
    label = f"robots/{bodyfiles.file_name(robot_id, 'self')}"
    problems = []
    for key, fact in pairs:
        entry = held.get(key) if isinstance(held.get(key), dict) else {}
        if not (entry.get("value") == fact.value and bodyfiles._evidence(entry).get("class") == "self_measured"):
            problems.append(f"{key}: self_measured {show(fact.value)} but {label} does not hold it"
                            + (f" ({error})" if error else ""))
        if not (Path(root) / fact.evidence.data).exists():
            problems.append(f"{key}: self_measured {show(fact.value)} but its raw data {fact.evidence.data} does not "
                            "exist (measured on another machine, or deleted): measure it again")
    return problems


def _policy_problems(root, pairs):
    """B0: a policy value is the value of its key in arena/policy.yaml."""
    try:
        policy = policy_file.load_policy(policy_file.policy_path(root))
    except policy_file.PolicyError as exc:
        return [f"{key}: policy {show(fact.value)} but arena/policy.yaml does not load ({exc})" for key, fact in pairs]
    problems = []
    for key, fact in pairs:
        name = fact.evidence.key
        if name not in policy:
            problems.append(f"{key}: policy key {name!r} is not in arena/policy.yaml")
        elif policy.value(name) != fact.value:
            problems.append(f"{key}: policy {show(fact.value)} but arena/policy.yaml {name} is "
                            f"{show(policy.value(name))}")
    return problems


def evidence_problems(root, robot_id, profile, facts):
    """Problems of loaded facts (key -> schema.Fact) of classes observed, measured, emulated, self_measured and
    policy (B0)."""
    by_class = {cls: [(k, f) for k, f in facts.items() if f.evidence_class == cls]
                for cls in ("observed", "measured", "emulated", "self_measured", "policy")}
    problems = _self_measured_problems(root, robot_id, by_class["self_measured"]) if by_class["self_measured"] else []
    problems += _policy_problems(root, by_class["policy"]) if by_class["policy"] else []
    if by_class["observed"]:
        doc, why = read_manifest(root, "observed", robot_id)
        where = f"knowledge/observed/{robot_id}.json"
        for key, fact in by_class["observed"]:
            if doc is None:
                problems.append(f"{key}: observed {show(fact.value)} but {where} {why}")
            elif not _manifest_holds(doc, key, fact.value, facts):
                problems.append(f"{key}: observed {show(fact.value)} but {where} does not list it")
    for cls in ("measured", "emulated"):
        if not by_class[cls]:
            continue
        if cls == "emulated" and profile == "desktop":
            problems += [f"{key}: emulated value {show(fact.value)} on the desktop profile (the desktop never takes "
                         "an emulated value)" for key, fact in by_class[cls]]
            continue
        held, error = _overlay_facts(root, robot_id, cls)
        label = f"robots/{bodyfiles.file_name(robot_id, cls)}"
        for key, fact in by_class[cls]:
            entry = held.get(key) if isinstance(held.get(key), dict) else {}
            ok = entry.get("value") == fact.value and bodyfiles._evidence(entry).get("class") == cls
            problems += [] if ok else [f"{key}: {cls} {show(fact.value)} but {label} does not hold it"
                                       + (f" ({error})" if error else "")]
    return problems


def topic_problems(root, robot_id, profile, facts, code_facts, repo_names):
    """Body topics and services that no extracted fact names and the profile's manifest does not list."""
    evidence = "observed" if profile == "desktop" else "emulated"
    doc, why = read_manifest(root, evidence, robot_id)
    where = f"knowledge/{evidence}/{robot_id}.json"
    repos = f"repos {', '.join(repo_names)}" if repo_names else "no repo listed for this robot"
    problems = []
    for key in TOPIC_KEYS + SERVICE_KEYS:
        fact = facts.get(key)
        if fact is None or not fact.known:
            continue
        kinds, what = (TOPIC_KINDS, "topic") if key in TOPIC_KEYS else (SERVICE_KINDS, "service")
        named = {ros_name(n) for f in code_facts if (n := _interface_name(f, kinds)) is not None}
        named |= {ros_name(f.value) for f in code_facts if isinstance(f.value, str)
                  and f.base_key.rsplit(".", 1)[-1] == what}
        listed = manifest_names(doc, "topics" if what == "topic" else "services") if doc is not None else frozenset()
        values = fact.value if isinstance(fact.value, list) else [fact.value]
        problems += [f"{key}: {what} {show(v)} is neither in the extracted facts ({repos}) nor in {where}"
                     + ("" if doc is not None else f" (that file {why})")
                     for v in values if ros_name(v) not in named | listed]
    return problems


# ------------------------------------------------------------------------------- reach and views


def _launch_entries(facts):
    """({(repo, path): {target: {field: value}}}, {(repo, path): {node id: {field: value}}}) of launch facts."""
    includes, nodes = {}, {}
    for f in facts:
        for regex, table, name in ((_LAUNCH_INCLUDE_RE, includes, "target"), (_LAUNCH_NODE_RE, nodes, "id")):
            match = regex.fullmatch(f.base_key)
            if match:
                entries = table.setdefault((f.repo, f.path), {})
                entries.setdefault(match[name], {})[match["field"]] = f.value
    return includes, nodes


def _packages(facts):
    """{package name: [(repo, package dir)]} from pkg.<pkg>.name facts (package.xml)."""
    out = {}
    for f in facts:
        if _PKG_KEY_RE.fullmatch(f.base_key) and isinstance(f.value, str):
            out.setdefault(f.value, []).append((f.repo, posixpath.dirname(f.path)))
    return out


def _under(path, directory):
    return directory == "" or path.startswith(directory + "/")


def _executable_files(facts, repo, pkg_dir, executable):
    """Source files of a package's executable: CMake add_executable sources, setup.py console_scripts modules."""
    out = set()
    for f in facts:
        if f.repo != repo or posixpath.dirname(f.path) != pkg_dir:
            continue
        cmake, entry = _CMAKE_EXE_RE.fullmatch(f.base_key), _ENTRY_RE.fullmatch(f.base_key)
        if cmake and cmake["exe"] == executable:
            files = f.value if isinstance(f.value, tuple) else (f.value,) if isinstance(f.value, str) else ()
            out |= {posixpath.normpath(posixpath.join(pkg_dir, name)) for name in files}
        elif entry and entry["exe"] == executable and isinstance(f.value, str) and ":" in f.value:
            module = f.value.split(":", 1)[0].strip().replace(".", "/")
            out.add(posixpath.normpath(posixpath.join(pkg_dir, module + ".py")))
    return out


def _node_files(facts, repo, pkg_dir, names):
    """Files of a package holding a ros.<node>.name fact with one of these names (when the build files do not
    say which sources an executable has, e.g. sources from a CMake variable)."""
    return {f.path for f in facts if f.repo == repo and _under(f.path, pkg_dir)
            and _ROS_NODE_NAME_RE.fullmatch(f.base_key) and f.value in names}


def reached_files(facts, paths, car_repos):
    """(repo, path) of files outside the car repos that the car repos' launch files reach: included launch files
    (by package and file name) and the sources of launched executables, followed through included files.
    Entries marked disabled are not followed."""
    includes, nodes = _launch_entries(facts)
    packages = _packages(facts)
    todo = [key for key in set(includes) | set(nodes) if key[0] in car_repos]
    seen, reached = set(todo), set()
    while todo:
        here = todo.pop()
        found = set()
        for target, entry in includes.get(here, {}).items():
            if entry.get("disabled") is True:
                continue
            names = {posixpath.basename(target)} | ({posixpath.basename(entry["file"])}
                                                    if isinstance(entry.get("file"), str) else set())
            for repo, pkg_dir in packages.get(entry.get("package"), []):
                found |= {(repo, p) for p in paths.get(repo, ()) if posixpath.basename(p) in names
                          and _under(p, pkg_dir)}
        for entry in nodes.get(here, {}).values():
            if entry.get("disabled") is True or not isinstance(entry.get("executable"), str):
                continue
            for repo, pkg_dir in packages.get(entry.get("package"), []):
                files = _executable_files(facts, repo, pkg_dir, entry["executable"]) or _node_files(
                    facts, repo, pkg_dir, {entry["executable"], entry.get("name")} - {None})
                found |= {(repo, p) for p in files}
        reached |= found
        todo += [key for key in found - seen if key in includes or key in nodes]
        seen |= found
    return frozenset((repo, path) for repo, path in reached if repo not in car_repos)


def desktop_view(raw, robots_dir, robot_id):
    """The body with its measured overlay applied, then (B0) a self-measured overlay of profile desktop, never the
    emulated one; None when any of them does not validate."""
    model, problems = schema.validate_file(raw, "body", robot_id)
    if model is None:
        return None
    merged = model
    for kind, loader in (("measured", bodyfiles.load_measured), ("self", bodyfiles.load_self)):
        try:
            data = loader(robots_dir, robot_id)
        except bodyfiles.BodyError:
            return None
        if data is None:
            continue
        overlay, problems = schema.validate_file(data, kind, robot_id)
        if overlay is None:
            return None
        if kind == "self" and overlay.profile != "desktop":
            continue
        merged, problems = body_loader.apply_facts(merged, schema.overlay_facts(overlay))
        if problems:
            return None
    return merged


def _source_roots(root, environ, robot_id):
    """scripts/body.py default_source_roots, given the robot id when its signature takes one."""
    params = inspect.signature(bodyfiles.default_source_roots).parameters
    given = {"root": root, "environ": environ, "robot_id": robot_id}
    return bodyfiles.default_source_roots(**{name: given[name] for name in params if name in given})


def _same_commit(recorded, pinned):
    """The body's commit (7-40 hex digits) names the fleet's pinned 40-hex commit."""
    return (isinstance(recorded, str) and isinstance(pinned, str) and len(recorded) >= 7
            and pinned.lower().startswith(recorded.lower()))


# ------------------------------------------------------------------------------------------ one robot


@dataclass(frozen=True)
class RobotResult:
    robot_id: str
    problems: tuple
    gaps: tuple
    summary: str


def _index(root, robot_id, profile):
    """(repos, code facts, index document, problems); repos / facts None when they cannot be used."""
    try:
        repos = [dict(r) for r in fleet_repos(root, profile, robot_id)]
        doc = load_index(root, robot_id, profile)
    except Exception as exc:  # noqa: BLE001 - any refusal (missing, malformed, stale, no module) is a FAIL
        return None, None, None, [f"knowledge index refused: {type(exc).__name__}: {exc}"]
    problems = index_problems(doc, robot_id, repos, profile)
    if problems:
        return repos, None, None, problems
    return repos, tuple(_code_fact(raw) for raw in doc["facts"]), doc, []


def _ignored_gaps(code_facts, used, roles, reached):
    gaps, unreached = [], {}
    for f in code_facts:
        if f.cls == "unresolved" or f.ident in used:
            continue
        if roles.get(f.repo) == "car" or (f.repo, f.path) in reached:
            tag = ", inferred" if f.cls == "inferred" else ""
            gaps.append(f"code fact the body ignores: {f.key} = {show(f.value)} ({f.where()}{tag})")
        else:
            facts_n, files = unreached.get(f.repo, (0, frozenset()))
            unreached = {**unreached, f.repo: (facts_n + 1, files | {f.path})}
    gaps += [f"code fact the body ignores: {n} more facts in {len(files)} files of {repo} ({roles.get(repo)}) "
             "not reached from the car's launch files" for repo, (n, files) in unreached.items()]
    return gaps


def lint_robot(root, robot_id, profile, environ):
    """RobotResult of one robot: FAIL problems (without the prefix) and gap lines."""
    robots_dir = Path(root) / "robots"
    try:
        raw = bodyfiles.load_body(robots_dir, robot_id)
    except bodyfiles.BodyError as exc:
        return RobotResult(robot_id, (f"body file: {exc}",), (), "")
    problems, gaps, used = [], [], set()
    try:
        loaded = load_agent_body(robots_dir, robot_id, profile)
    except BodyLoadError as exc:
        loaded = None
        problems.append(f"body does not load on {profile}: {exc}")
    repos, code_facts, doc, index_found = _index(root, robot_id, profile)
    problems += index_found
    pins = {r["name"]: r for r in repos or []}
    roles = {name: ("car" if r.get("role") == "car" else "dependency") for name, r in pins.items()}
    sources = raw.get("sources") if isinstance(raw, dict) and isinstance(raw.get("sources"), dict) else {}
    mismatched = set()
    for name, pin in pins.items():
        entry = sources.get(name)
        if isinstance(entry, dict) and not _same_commit(entry.get("commit"), pin.get("commit")):
            mismatched.add(name)
            problems.append(f"source {name}: the body records commit {entry.get('commit')}, fleet.{profile}.yaml "
                            f"pins {pin.get('commit')} ({roles[name]} repo)")
    body_facts = bodyfiles.file_facts(raw)
    matched, foreign = 0, {}
    for key, fact in body_facts.items():
        evidence = bodyfiles._evidence(fact)
        parsed = schema.parse_citation(evidence.get("source")) if evidence.get("class") == "declared" else None
        if parsed is None or repos is None:
            continue
        name, path, start, end = parsed
        if name not in pins:
            foreign[key] = fact
            continue
        if code_facts is None or name in mismatched:
            continue
        found, holding = claim_problems(key, fact.get("value"), path, start, end,
                                        [f for f in code_facts if f.repo == name])
        problems += [f"{key} ({evidence['source']}): {p}" for p in found]
        used |= set(holding)
        matched += 0 if found else 1
    if foreign:
        roots = _source_roots(root, environ, robot_id)
        for key, fact in foreign.items():
            found = bodyfiles.verify_citations({"sources": sources, "facts": {key: fact}}, roots)
            problems += [p for p in found if p not in problems]
            evidence = bodyfiles._evidence(fact)
            gaps += [] if found else [
                f"claim without car-code evidence: {key} = {show(fact.get('value'))} declared from "
                f"{schema.parse_citation(evidence['source'])[0]} ({evidence['source']}), not the car's code"]
    if loaded is not None:
        problems += evidence_problems(root, robot_id, profile, loaded.facts)
        if code_facts is not None:
            problems += topic_problems(root, robot_id, profile, loaded.facts, code_facts, list(pins))
    gaps = _gap_report(root, robot_id, raw, body_facts, code_facts, doc, pins, roles, used, gaps)
    summary = (f"{robot_id} ({profile}): {matched} declared facts match the extracted code facts, "
               f"{len(foreign)} declared from other sources")
    return RobotResult(robot_id, tuple(problems), tuple(gaps), summary)


def _gap_report(root, robot_id, raw, body_facts, code_facts, doc, pins, roles, used, foreign_gaps):
    robots_dir = Path(root) / "robots"
    view = desktop_view(raw, robots_dir, robot_id)
    flat = schema.flatten(view) if view is not None else {}
    blocks = [f"unknown blocks {', '.join(by)}: {key}" for key, by in schema.required_facts(view).items()
              if not flat[key].known] if view is not None else []
    facts = code_facts or ()
    notes = {key: bodyfiles._evidence(f).get("note") for key, f in body_facts.items()}
    note_used = {key: set(note_uses(note, facts)) for key, note in notes.items()}
    used = used | {ident for idents in note_used.values() for ident in idents}
    claims = list(foreign_gaps)
    if code_facts is not None:
        claims += [f"claim without car-code evidence: {key} = {show(f.get('value'))} inferred: {_short(notes[key])}"
                   for key, f in body_facts.items()
                   if bodyfiles._evidence(f).get("class") == "inferred" and not note_used[key]]
        claims += [f"topic names assume no namespace, but {f.key} = {show(f.value)} ({f.where()})"
                   for f in facts if _NAMESPACE_RE.fullmatch(f.base_key) and f.value is not None]
    reached = reached_files(facts, index_paths(doc, facts), {n for n, r in roles.items() if r == "car"}) \
        if code_facts is not None else frozenset()
    ignored = _ignored_gaps(facts, used, roles, reached) if code_facts is not None else []
    return blocks + claims + ignored + _d0_gaps(root, robot_id, body_facts, flat, facts, pins, roles, note_used,
                                               reached) + _index_gaps(doc)


def _index_gaps(doc):
    found = (doc or {}).get("gaps")
    return [f"index: {g}" for g in found if isinstance(g, str)] if isinstance(found, list) else []


def _d0_gaps(root, robot_id, body_facts, flat, facts, pins, roles, note_used, reached):
    emulated, _ = _overlay_facts(root, robot_id, "emulated")
    out = []
    for key, fact in flat.items():
        if fact.known:
            continue
        filled = emulated.get(key) if isinstance(emulated.get(key), dict) else None
        out.append(f"unknown, measured in {measuring_phase(key)}: {key}"
                   + (f" (the laptop runs on the emulated value {show(filled['value'])})"
                      if filled is not None and "value" in filled else ""))
    by_ident = {f.ident: f for f in facts}
    for key, fact in body_facts.items():
        evidence = bodyfiles._evidence(fact)
        # B1: an observed / measured value in the desktop view settles what the body file's evidence left open
        settled = key in flat and flat[key].evidence_class in ("observed", "measured")
        if evidence.get("class") in (None, "unknown") or settled:
            continue
        parsed = schema.parse_citation(evidence.get("source")) if evidence.get("class") == "declared" else None
        resting = ({parsed[0]} if parsed else set()) | {by_ident[i].repo for i in note_used.get(key, ())}
        out += [f"waits on D0: {key} = {show(fact.get('value'))} rests on {repo} @{str(pins[repo].get('commit'))[:12]}, "
                "a dependency whose commit on the car is unknown"
                for repo in sorted(resting) if repo in pins and roles[repo] == "dependency"]
        note = evidence.get("note")
        if isinstance(note, str) and _D0_RE.search(note):
            out.append(f"waits on D0: {key} = {show(fact.get('value'))} {evidence['class']}, note says: {_short(note)}")
    out += [f"waits on D0: code fact {f.key} = {show(f.value)} ({f.where()}): {_short(f.note)}" for f in facts
            if isinstance(f.note, str) and _D0_RE.search(f.note)
            and (roles.get(f.repo) == "car" or (f.repo, f.path) in reached)]
    return out


# ----------------------------------------------------------------------------------------------- CLI


def run(root, profile, robot_ids, environ, gaps_only=False):
    """(output lines, problem count, gap count) of the lint of robot_ids on a profile."""
    results = [lint_robot(root, robot_id, profile, environ) for robot_id in robot_ids]
    checks = [] if gaps_only else [
        line for r in results
        for line in ([f"FAIL  {r.robot_id}: {p}" for p in r.problems] or [f"ok    {r.summary}"])]
    gap_lines = [f"GAP   {r.robot_id}: {g}" for r in results for g in r.gaps]
    count = sum(len(r.problems) for r in results)
    verdict = (f"BODY LINT: OK ({len(results)} robots, {len(gap_lines)} gaps)" if count == 0
               else f"BODY LINT: FAIL ({count} problems)")
    return checks + gap_lines + [verdict], count, len(gap_lines)


def _parser():
    parser = argparse.ArgumentParser(prog="body_lint.py",
                                     description="HIVE body lint: robot bodies against their car's code, gap report.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT),
                        help="directory holding robots/, knowledge/, fleet.*.yaml and .env (default: the repo root)")
    parser.add_argument("--profile", choices=fleet.PROFILES, default=None,
                        help="laptop or desktop (default: HIVE_FLEET, else the .env line)")
    parser.add_argument("--gaps-only", action="store_true", help="print only the gap report and the verdict")
    parser.add_argument("robot_ids", nargs="*", metavar="robot_id", help="robots to lint (default: the whole fleet)")
    return parser


def _fleet_ids(data, profile):
    robots = data.get("robots") if isinstance(data, dict) else None
    if not isinstance(robots, list):
        raise fleet.FleetError(f"fleet.{profile}.yaml has no robots list")
    return [r["id"] for r in robots if isinstance(r, dict) and isinstance(r.get("id"), str)]


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    environ = os.environ if environ is None else environ
    root = Path(args.root)
    try:
        profile = args.profile or fleet.resolve_profile(environ, root / ".env")
        known = _fleet_ids(fleet.load_fleet(root / f"fleet.{profile}.yaml"), profile)
    except fleet.FleetError as exc:
        print(f"body_lint.py: {exc}", file=sys.stderr)
        return 1
    unknown = [rid for rid in args.robot_ids if rid not in known]
    if unknown:
        print(f"body_lint.py: unknown robot id {', '.join(unknown)} in fleet.{profile}.yaml "
              f"(known: {', '.join(known)})", file=sys.stderr)
        return 2
    lines, count, _ = run(root, profile, list(dict.fromkeys(args.robot_ids)) or known, environ,
                          gaps_only=args.gaps_only)
    print("\n".join(lines))
    return 0 if count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
