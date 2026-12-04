#!/usr/bin/env python3
"""The frozen Hive contracts between two Hive trees, and every other contract change with its verdict (Phase A9).

    scripts/contract_diff.py OLD NEW [--repo HIVE] [--decisions DECISIONS.md] [--phase A9|B7]

OLD and NEW are each a directory (a copy of a Hive tree) or a commit in --repo (default $HIVE, else
~/hive_ws/src/hive). Read-only: files are read with `git show`, nothing is checked out.

Frozen (any difference FAILs):
  1. ros/hive_interfaces/action/ExecuteSkill.action and srv/FleetControl.srv byte-identical;
  2. the envelope and event models in backend/hive_exec/contracts.py (Strict, TaskEnvelope, TaskStatus,
     TERMINAL_STATUSES, TaskError, TaskEvent and their schema ids) identical, and SkillKind only gains the
     phase's skills;
  3. per frozen skill in FakeWorld.execute, the set of (status, result keys, observation kinds and keys) of
     every Outcome(...) it returns identical.

--phase (default A9) names the change being reviewed:
  A9  OLD before A8 (b46e325): SkillKind may gain map_area; the six original skills' outcomes are frozen.
  B7  OLD at A8 or later (035fbe6): SkillKind may gain find_object, watch_robot, locate_self, observe_object and
      fetch_object; the original six and map_area are frozen; the new skills' branches are listed, not compared.

Everything else that changed in contracts.py and catalog.py must be claimed by an item of the phase; an unclaimed
change FAILs. Each detected item prints its evidence and its verdict, which is read from the DECISIONS.md line
`<phase>: contract <item>: <verdict>`; a detected item without that line FAILs.

Exit 0 PASS, 1 FAIL, 2 a source that is neither a directory nor a commit.
"""
import argparse
import ast
import dataclasses
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ACTION_FILE = "ros/hive_interfaces/action/ExecuteSkill.action"
SRV_FILE = "ros/hive_interfaces/srv/FleetControl.srv"
CONTRACTS = "backend/hive_exec/contracts.py"
CATALOG = "backend/hive_exec/catalog.py"
EXECUTIVE = "backend/hive_exec/executive.py"
FAKE_WORLD = "backend/hive_exec/sim/fake_world.py"
FLEET_REPORT = "backend/hive_exec/fleet_report.py"
ENVELOPE_SCHEMA = "backend/hive_exec/schemas/task_envelope.v1.json"
PLAN_SCHEMA = "backend/hive_exec/schemas/plan_proposal.v1.json"
SERVER = "bridge/server.mjs"

FROZEN_FILES = (ACTION_FILE, SRV_FILE)
FROZEN_NAMES = ("Strict", "TASK_ENVELOPE_SCHEMA", "TaskEnvelope", "TaskStatus", "TERMINAL_STATUSES", "TaskError",
                "TASK_EVENT_SCHEMA", "TaskEvent")
ORIGINAL_SKILLS = ("navigate_to", "inspect_area", "capture_image", "scan_route", "pick_object", "place_object")
SKILLKIND_ADDED = frozenset({"map_area"})  # A9
B7_SKILLS = ("find_object", "watch_robot", "locate_self", "observe_object", "fetch_object")
OUTCOME_FIELDS = ("status", "result", "error", "observations", "energy_used_pct")
SHORT = 200


@dataclasses.dataclass(frozen=True)
class Phase:
    id: str  # also the DECISIONS.md verdict prefix
    skillkind_added: frozenset  # SkillKind values this phase may add
    frozen_skills: tuple  # fake-world skills whose Outcome signatures must stay identical
    new_skills_item: str  # the item that lists the new skills' fake-world branches


PHASES = {
    "A9": Phase("A9", SKILLKIND_ADDED, ORIGINAL_SKILLS, "map_area"),
    "B7": Phase("B7", frozenset(B7_SKILLS), ORIGINAL_SKILLS + ("map_area",), "autonomy"),
}


@dataclasses.dataclass(frozen=True)
class Item:
    id: str
    title: str
    names: dict  # file -> frozenset of top-level names this item explains
    files: tuple = ()  # files whose any change this item explains
    phases: tuple = ("A9", "B7")  # the phases this item reviews


ITEMS = (
    Item("object_label", "open-vocabulary ObjectLabel, aliases canonicalised upstream",
         {CONTRACTS: frozenset({"ObjectLabel", "ObjectQuery"}),
          CATALOG: frozenset({"LABEL_PATTERN", "LABEL_ALIASES", "canonical_label", "ObjectProfile",
                              "OBJECT_PROFILES", "profile_for"})}),
    Item("object_id", "the ObjectId pattern", {CONTRACTS: frozenset({"ObjectId"})}),
    Item("map_area", "map_area and area_mapped",
         {CONTRACTS: frozenset({"SkillKind", "MapArea", "MapAreaId", "Action", "AreaMappedGoal", "Goal",
                                "Observation"}),
          CATALOG: frozenset({"MAP_AREAS"})}, phases=("A9",)),
    Item("object_held", "the object_held goal", {CONTRACTS: frozenset({"ObjectHeldGoal", "Goal"})}),
    Item("reset_world_seed", "reset world/seed through the bridge", {}),
    Item("fleet_report", "the fleet report", {}, (FLEET_REPORT,)),
    Item("timeouts", "the per-skill timeouts", {CATALOG: frozenset({"SKILLS"})}),
    Item("descriptors", "the Executive's robot descriptors",
         {CATALOG: frozenset({"RobotDescriptor", "ROBOTS"})}),
    Item("planner_internal", "planner proposal, preview and provenance shapes",
         {CONTRACTS: frozenset({"PlanProposal", "NextStagePreview", "PreviewDiff", "PreviewDiffItem", "PreviewText",
                                "ExecutionPlan", "ValidationReport", "PlannerRecord", "PLANNER_KIND_ALIASES",
                                "normalize_planner_kind"})},
         (PLAN_SCHEMA,)),
    Item("envelope_schema", "the published task-envelope JSON schema",
         {CONTRACTS: frozenset({"task_envelope_json_schema"})}, (ENVELOPE_SCHEMA,)),
    Item("autonomy", "the B7 skills find_object, watch_robot, locate_self, observe_object and fetch_object",
         {CONTRACTS: frozenset({"SkillKind", "Action", "FindObject", "WatchRobot", "LocateSelf", "ObserveObject",
                                "FetchObject", "ObjectPhrase", "PHRASE_PATTERN"}),
          CATALOG: frozenset({"AUTONOMY_SKILLS", "normalize_phrase", "phrase_label", "found_object_id"})},
         phases=("B7",)),
)


# --- sources ------------------------------------------------------------------------------------------------------

class SourceError(Exception):
    pass


class Source:
    """A Hive tree: a directory, or a commit read with `git show` (never checked out)."""

    def __init__(self, spec, repo=None):
        self.spec = spec
        if os.path.isdir(spec):
            self.kind, self.root, self.label = "dir", Path(spec), f"dir {spec}"
            return
        if repo is None:
            raise SourceError(f"{spec}: not a directory and no --repo to resolve it in")
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "--quiet", f"{spec}^{{commit}}"],
                             capture_output=True, text=True)
        if out.returncode != 0:
            raise SourceError(f"{spec}: neither a directory nor a commit in {repo}")
        self.kind, self.repo, self.commit = "git", str(repo), out.stdout.strip()
        self.label = f"git {self.commit[:12]} ({spec})"

    def read_bytes(self, rel):
        if self.kind == "dir":
            path = self.root / rel
            return path.read_bytes() if path.is_file() else None
        out = subprocess.run(["git", "-C", self.repo, "show", f"{self.commit}:{rel}"], capture_output=True)
        return out.stdout if out.returncode == 0 else None

    def read(self, rel):
        data = self.read_bytes(rel)
        return None if data is None else data.decode("utf-8")


PINS = Path(__file__).resolve().parent / "pins.sh"


def pin(name):
    """A pinned commit as scripts/pins.sh resolves it: $name, else the file's `name="${name:-<sha>}"` default.
    SourceError when there is neither."""
    value = os.environ.get(name)
    if value:
        return value
    found = re.search("^" + re.escape(name) + r'="\$\{' + re.escape(name) + r':-([0-9a-f]{40})\}"',
                      PINS.read_text(encoding="utf-8"), re.M)
    if found is None:
        raise SourceError(f"{PINS.name}: no {name} pin")
    return found.group(1)


def hive_checkout():
    """The Hive checkout as scripts/pins.sh resolves it: $HIVE, else $HIVE_WS/src/hive, else ~/hive_ws/src/hive."""
    ws = Path(os.environ.get("HIVE_WS") or Path.home() / "hive_ws")
    return os.environ.get("HIVE") or str(ws / "src" / "hive")


def pinned_source(commit=None, repo=None):
    """The pinned Hive commit (pin HIVE_COMMIT) as a Source in the Hive checkout. SourceError when there is no pin."""
    return Source(commit or pin("HIVE_COMMIT"), repo=repo or hive_checkout())


# --- python structure ---------------------------------------------------------------------------------------------

def top_level(src):
    """Top-level classes, functions and assignments of a module: name -> unparsed definition."""
    out = {}
    for node in ast.parse(src or "").body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = ast.unparse(node)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = ast.unparse(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            out[node.target.id] = ast.unparse(node)
    return out


def name_changes(old_src, new_src):
    """name -> 'added' | 'removed' | 'changed' for every top-level definition that differs."""
    old, new = top_level(old_src), top_level(new_src)
    out = {}
    for name in sorted(set(old) | set(new)):
        if name not in old:
            out[name] = "added"
        elif name not in new:
            out[name] = "removed"
        elif old[name] != new[name]:
            out[name] = "changed"
    return out


def literal_values(src, name):
    """The string values of `name = Literal[...]` at module level, or None when absent."""
    for node in ast.parse(src or "").body:
        value = None
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            value = node.value
        if isinstance(value, ast.Subscript):
            return [c.value for c in ast.walk(value.slice) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
    return None


def set_values(src, name):
    """The string values of a module-level `name = {...}` (a set, tuple or list display), or None when absent."""
    for node in ast.parse(src or "").body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets) \
                and isinstance(node.value, (ast.Set, ast.Tuple, ast.List)):
            return [e.value for e in node.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
    return None


def class_fields(src, name):
    for node in ast.parse(src or "").body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return [s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
    return None


def _members(src, name):
    """Fields and methods of a top-level class: member -> unparsed statement, or None when not a class."""
    for node in ast.parse(src or "").body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            out = {}
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    out[stmt.target.id] = ast.unparse(stmt)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{stmt.name}()"] = f"def {stmt.name}(...)"
                elif isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                    out[stmt.targets[0].id] = ast.unparse(stmt)
            return out
    return None


def member_diff(old_src, new_src, name):
    """One line per class member added (+), removed (-) or changed (~), or None when either side is no class."""
    a, b = _members(old_src, name), _members(new_src, name)
    if a is None or b is None:
        return None
    out = []
    for key in dict.fromkeys([*a, *b]):
        if key not in a:
            out.append(f"+ {b[key]}")
        elif key not in b:
            out.append(f"- {a[key]}")
        elif a[key] != b[key]:
            out.append(f"~ {a[key]}  ->  {b[key]}")
    return out


def _one_line(text):
    return text if "\n" not in text and len(text) <= SHORT else None


# --- fake world outcomes ------------------------------------------------------------------------------------------

def _branch_skill(test):
    if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "skill"
            and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
            and isinstance(test.comparators[0], ast.Constant) and isinstance(test.comparators[0].value, str)):
        return test.comparators[0].value
    return None


def _branches(body):
    for stmt in body:
        node = stmt
        while isinstance(node, ast.If):
            skill = _branch_skill(node.test)
            if skill is None:
                break
            yield skill, node.body
            node = node.orelse[0] if len(node.orelse) == 1 and isinstance(node.orelse[0], ast.If) else None


class _Scope:
    """Assignments inside one skill branch: plain names and `name["key"] = ...` subscripts."""

    def __init__(self, stmts):
        self.values, self.keys = {}, {}
        for stmt in stmts:
            for node in ast.walk(stmt):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and node.value is not None:
                        self.values.setdefault(target.id, []).append(node.value)
                    elif (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
                          and isinstance(target.slice, ast.Constant)):
                        self.keys.setdefault(target.value.id, set()).add(str(target.slice.value))

    def dict_keys(self, expr, depth=0):
        if expr is None:
            return frozenset()
        if isinstance(expr, ast.Dict):
            keys = set()
            for key, value in zip(expr.keys, expr.values):
                keys.add(str(key.value) if isinstance(key, ast.Constant) else
                         f"**{ast.unparse(value)}" if key is None else f"<{ast.unparse(key)}>")
            return frozenset(keys)
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "dict":
            return frozenset(k.arg or f"**{ast.unparse(k.value)}" for k in expr.keywords)
        if isinstance(expr, ast.Name) and depth < 4 and (expr.id in self.values or expr.id in self.keys):
            keys = set(self.keys.get(expr.id, ()))
            for value in self.values.get(expr.id, ()):
                keys |= self.dict_keys(value, depth + 1)
            return frozenset(keys)
        return frozenset({f"<{ast.unparse(expr)}>"})

    def strings(self, expr, depth=0):
        if isinstance(expr, ast.Constant):
            return {str(expr.value)}
        if isinstance(expr, ast.IfExp):
            return self.strings(expr.body, depth) | self.strings(expr.orelse, depth)
        if isinstance(expr, ast.Name) and depth < 4 and expr.id in self.values:
            out = set()
            for value in self.values[expr.id]:
                out |= self.strings(value, depth + 1)
            return out
        return {f"<{ast.unparse(expr)}>"}

    def observations(self, expr, depth=0):
        if expr is None or (isinstance(expr, ast.Constant) and expr.value is None):
            return frozenset()
        if isinstance(expr, (ast.List, ast.Tuple)):
            out = set()
            for elt in expr.elts:
                out |= self._entries(elt.value if isinstance(elt, ast.Starred) else elt, depth)
            return frozenset(out)
        if isinstance(expr, ast.ListComp):
            return frozenset(self._entries(expr.elt, depth))
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            return self.observations(expr.left, depth) | self.observations(expr.right, depth)
        if isinstance(expr, ast.Name) and depth < 4 and expr.id in self.values:
            out = set()
            for value in self.values[expr.id]:
                out |= self.observations(value, depth + 1)
            return frozenset(out)
        return frozenset({(f"<{ast.unparse(expr)}>", frozenset())})

    def _entries(self, expr, depth):
        if isinstance(expr, ast.Dict):
            kind = "<no kind>"
            for key, value in zip(expr.keys, expr.values):
                if isinstance(key, ast.Constant) and key.value == "kind":
                    kind = "|".join(sorted(self.strings(value)))
            return {(kind, self.dict_keys(expr))}
        if isinstance(expr, ast.Name) and depth < 4 and expr.id in self.values:
            out = set()
            for value in self.values[expr.id]:
                out |= self._entries(value, depth + 1) if isinstance(value, (ast.Dict, ast.Name)) else \
                    set(self.observations(value, depth + 1))
            return out
        return {(f"<{ast.unparse(expr)}>", frozenset())}


def _execute(tree):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "FakeWorld":
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "execute":
                    return item
    return None


def outcome_signatures(src):
    """skill -> set of (status, result keys, observation (kind, keys) set), one per Outcome(...) in its branch.

    Returns None when the module has no FakeWorld.execute."""
    tree = ast.parse(src or "")
    fn = _execute(tree)
    if fn is None:
        return None
    fields = class_fields(src, "Outcome") or list(OUTCOME_FIELDS)
    sigs = {}
    for skill, body in _branches(fn.body):
        scope = _Scope(body)
        found = sigs.setdefault(skill, set())
        for stmt in body:
            for node in ast.walk(stmt):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Outcome"):
                    continue
                args = dict(zip(fields, node.args))
                args.update({k.arg: k.value for k in node.keywords if k.arg})
                status = args.get("status")
                status = status.value if isinstance(status, ast.Constant) else f"<{ast.unparse(status)}>"
                found.add((status, scope.dict_keys(args.get("result")), scope.observations(args.get("observations"))))
    return sigs


def fmt_outcome(sig):
    status, result, obs = sig
    entries = ", ".join(f"{kind}{sorted(keys)}" for kind, keys in sorted(obs, key=lambda e: (e[0], sorted(e[1]))))
    return f"{status} result={sorted(result)} obs=[{entries}]"


# --- catalog / bridge evidence ------------------------------------------------------------------------------------

def _field_default(src, cls, field):
    for node in ast.parse(src or "").body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for stmt in node.body:
                if (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == field
                        and isinstance(stmt.value, ast.Constant)):
                    return stmt.value.value
    return None


def skill_timeouts(src):
    """skill -> timeout_s of each SkillDef(...) in the catalog, in catalog order: the keyword when given, else
    'default <SkillDef.timeout_s>' (None when the class gives no default either)."""
    default = _field_default(src, "SkillDef", "timeout_s")
    out = {}
    for node in ast.walk(ast.parse(src or "")):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "SkillDef"
                and node.args and isinstance(node.args[0], ast.Constant)):
            value = next((k.value for k in node.keywords if k.arg == "timeout_s"), None)
            if value is None:
                out[node.args[0].value] = None if default is None else f"default {default}"
            else:
                out[node.args[0].value] = value.value if isinstance(value, ast.Constant) else f"<{ast.unparse(value)}>"
    return out


def descriptor_keywords(src):
    """robot id -> keyword names of each RobotDescriptor(...) call in the catalog."""
    out = {}
    for node in ast.walk(ast.parse(src or "")):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "RobotDescriptor"
                and node.args and isinstance(node.args[0], ast.Constant)):
            out[node.args[0].value] = [k.arg for k in node.keywords if k.arg]
    return out


def reset_calls(src):
    return [line.strip() for line in (src or "").splitlines() if 'control("reset"' in line]


def fleet_schema_lines(src):
    return [line.strip() for line in (src or "").splitlines() if "fleet-report" in line][:3]


def decision_verdict(decisions_text, item_id, phase="A9"):
    match = re.search(rf"{re.escape(phase)}: contract {re.escape(item_id)}:\s*(.+)", decisions_text or "")
    return match.group(1).strip() if match else None


# --- the comparison -----------------------------------------------------------------------------------------------

@dataclasses.dataclass
class Report:
    lines: list
    problems: list

    @property
    def ok(self):
        return not self.problems

    def say(self, line):
        self.lines.append(line)

    def fail(self, message):
        self.problems.append(message)
        self.lines.append(f"FAIL  {message}")


def _frozen_files(old, new, report):
    for rel in FROZEN_FILES:
        a, b = old.read_bytes(rel), new.read_bytes(rel)
        if a is None or b is None:
            report.fail(f"{rel} missing in {'old' if a is None else 'new'}")
        elif a != b:
            report.fail(f"{rel} differs ({len(a)} -> {len(b)} bytes)")
        else:
            report.say(f"FROZEN  {rel} identical (sha256 {hashlib.sha256(a).hexdigest()[:16]}, {len(a)} bytes)")


def _envelope(old_c, new_c, report, phase):
    old_top, new_top = top_level(old_c), top_level(new_c)
    for name in FROZEN_NAMES:
        a, b = old_top.get(name), new_top.get(name)
        if a is None and b is None:
            continue
        if a != b:
            report.fail(f"{name} changed")
            report.say(f"  old: {a}")
            report.say(f"  new: {b}")
        else:
            report.say(f"FROZEN  {name} identical")
    old_k, new_k = literal_values(old_c, "SkillKind"), literal_values(new_c, "SkillKind")
    if old_k is None or new_k is None:
        report.fail(f"SkillKind missing in {'old' if old_k is None else 'new'} contracts")
        return
    added, removed = sorted(set(new_k) - set(old_k)), sorted(set(old_k) - set(new_k))
    if removed:
        report.fail(f"SkillKind removed {removed}")
    unexpected = [s for s in added if s not in phase.skillkind_added]
    if unexpected:
        report.fail(f"SkillKind added {unexpected}")
    if not removed and not unexpected:
        report.say(f"ENVELOPE SkillKind += {', '.join(added)}" if added else "ENVELOPE SkillKind unchanged")


def _outcomes(old_w, new_w, report, phase):
    old_s, new_s = outcome_signatures(old_w), outcome_signatures(new_w)
    if old_s is None or new_s is None:
        report.fail(f"no FakeWorld.execute in the {'old' if old_s is None else 'new'} fake world")
        return None, None
    for skill in phase.frozen_skills:
        a, b = old_s.get(skill), new_s.get(skill)
        if not a or not b:
            report.fail(f"{skill}: no Outcome(...) in the {'old' if not a else 'new'} fake world")
            continue
        if a != b:
            report.fail(f"{skill} outcomes differ")
            for sig in sorted(a - b, key=fmt_outcome):
                report.say(f"  old only: {fmt_outcome(sig)}")
            for sig in sorted(b - a, key=fmt_outcome):
                report.say(f"  new only: {fmt_outcome(sig)}")
        else:
            report.say(f"OUTCOMES {skill}: {len(a)} identical")
            for sig in sorted(a, key=fmt_outcome):
                report.say(f"  {fmt_outcome(sig)}")
    return old_s, new_s


def _evidence(item, old, new, changes, sigs, report, phase):
    """Lines that show what changed for one item, and any problem with it. Returns (detected, lines)."""
    lines, detected = [], False
    for rel, names in item.names.items():
        old_src, new_src = old.read(rel), new.read(rel)
        old_top, new_top = top_level(old_src), top_level(new_src)
        for name in sorted(names):
            how = changes.get(rel, {}).get(name)
            if how is None:
                continue
            detected = True
            a, b = old_top.get(name), new_top.get(name)
            members = member_diff(old_src, new_src, name) if how == "changed" else None
            if how == "changed" and _one_line(a) and _one_line(b):
                lines.append(f"  {name} (changed): {a}  ->  {b}")
            elif members is not None:
                lines.append(f"  {name} (changed) in {rel}:")
                lines.extend(f"    {line}" for line in members)
            elif how == "added" and _one_line(b):
                lines.append(f"  {name} (added): {b}")
            elif how == "added" and _members(new_src, name) is not None:
                fields = [m for m in _members(new_src, name) if not m.endswith("()")]
                lines.append(f"  {name} (added) in {rel}: fields {fields}")
            else:
                lines.append(f"  {name} ({how}) in {rel}")
    for rel in item.files:
        a, b = old.read_bytes(rel), new.read_bytes(rel)
        if a != b:
            detected = True
            lines.append(f"  {rel} {'added' if a is None else 'removed' if b is None else 'changed'}")
    old_s, new_s = sigs
    if item.id == phase.new_skills_item and new_s is not None:
        for skill in sorted(set(new_s) - set(old_s or {})):
            if skill in phase.skillkind_added:
                detected = True
                lines.append(f"  fake world {skill} (new skill):")
                lines.extend(f"    {fmt_outcome(sig)}" for sig in sorted(new_s[skill], key=fmt_outcome))
    if item.id == "reset_world_seed":
        a, b = reset_calls(old.read(SERVER)), reset_calls(new.read(SERVER))
        if a != b:
            detected = True
            lines.extend([f"  {SERVER} old: {line}" for line in a] + [f"  {SERVER} new: {line}" for line in b])
    if item.id == "timeouts" and detected:
        a, b = skill_timeouts(old.read(CATALOG)), skill_timeouts(new.read(CATALOG))
        lines.append("  catalog timeout_s (envelope bound le=600 is frozen):")
        lines.extend(f"    {skill}: {a.get(skill)} -> {b.get(skill)}" for skill in dict.fromkeys([*a, *b]))
    if item.id == "descriptors" and detected:
        a, b = descriptor_keywords(old.read(CATALOG)), descriptor_keywords(new.read(CATALOG))
        for robot in dict.fromkeys([*a, *b]):
            added = [k for k in b.get(robot, []) if k not in a.get(robot, [])]
            removed = [k for k in a.get(robot, []) if k not in b.get(robot, [])]
            lines.append(f"    RobotDescriptor({robot!r}): +{added} -{removed}")
    if item.id == "fleet_report" and detected:
        lines.extend(f"    {line}" for line in fleet_schema_lines(new.read(FLEET_REPORT)))
    if item.id == "envelope_schema" and detected:
        _check_envelope_schema(new, report, lines)
    return detected, lines


def _check_envelope_schema(new, report, lines):
    text = new.read(ENVELOPE_SCHEMA)
    if text is None:
        return
    try:
        schema = json.loads(text)
    except json.JSONDecodeError as exc:
        report.fail(f"envelope_schema: not JSON ({exc})")
        return
    props = schema.get("properties") or {}
    fields = class_fields(new.read(CONTRACTS), "TaskEnvelope") or []
    kinds = literal_values(new.read(CONTRACTS), "SkillKind") or []
    enum = (props.get("skill") or {}).get("enum") or []
    if sorted(props) != sorted(fields):
        report.fail(f"envelope_schema: properties {sorted(props)} != TaskEnvelope fields {sorted(fields)}")
    elif sorted(enum) != sorted(kinds):
        report.fail(f"envelope_schema: skill enum {sorted(enum)} != SkillKind {sorted(kinds)}")
    else:
        lines.append(f"  schema properties == TaskEnvelope fields ({len(fields)}); skill enum == SkillKind "
                     f"({len(kinds)})")


def compare(old, new, decisions_text, phase="A9"):
    phase = PHASES[phase]
    items = [i for i in ITEMS if phase.id in i.phases]
    report = Report([], [])
    report.say(f"PHASE {phase.id}: SkillKind may gain {sorted(phase.skillkind_added)}; frozen outcomes "
               f"{', '.join(phase.frozen_skills)}")
    _frozen_files(old, new, report)
    old_c, new_c = old.read(CONTRACTS), new.read(CONTRACTS)
    if old_c is None or new_c is None:
        report.fail(f"{CONTRACTS} missing in {'old' if old_c is None else 'new'}")
    else:
        _envelope(old_c, new_c, report, phase)
    sigs = _outcomes(old.read(FAKE_WORLD), new.read(FAKE_WORLD), report, phase)

    changes = {rel: {n: how for n, how in name_changes(old.read(rel), new.read(rel)).items()
                     if not (rel == CONTRACTS and n in FROZEN_NAMES)}
               for rel in (CONTRACTS, CATALOG)}
    claimed = {rel: set().union(*(i.names.get(rel, frozenset()) for i in items)) for rel in changes}
    for rel, names in changes.items():
        for name, how in names.items():
            if name not in claimed[rel]:
                report.fail(f"unreviewed change in {rel}: {name} ({how})")
    if sigs[1] is not None:
        for skill in sorted(set(sigs[1]) - set(sigs[0] or {}) - set(phase.frozen_skills) - phase.skillkind_added):
            report.fail(f"unreviewed new skill branch in {FAKE_WORLD}: {skill}")

    for item in items:
        detected, lines = _evidence(item, old, new, changes, sigs, report, phase)
        if not detected:
            continue
        report.say(f"CHANGE {item.id}: {item.title}")
        report.lines.extend(lines)
        verdict = decision_verdict(decisions_text, item.id, phase.id)
        if verdict is None:
            report.fail(f"{item.id}: no DECISIONS.md line '{phase.id}: contract {item.id}:'")
        else:
            report.say(f"  DECISIONS: {verdict}")
    report.say(f"CONTRACT_DIFF: {'PASS' if report.ok else 'FAIL'}"
               + ("" if report.ok else f" ({len(report.problems)} problem(s))"))
    return report


def main(argv=None):
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--repo", default=os.environ.get("HIVE") or str(Path.home() / "hive_ws/src/hive"))
    parser.add_argument("--decisions", default=str(here / "DECISIONS.md"))
    parser.add_argument("--phase", choices=sorted(PHASES), default="A9")
    args = parser.parse_args(argv)
    try:
        old, new = Source(args.old, args.repo), Source(args.new, args.repo)
    except SourceError as exc:
        print(f"CONTRACT_DIFF: ERROR {exc}")
        return 2
    decisions = Path(args.decisions).read_text() if Path(args.decisions).is_file() else ""
    print(f"contract_diff: old={old.label} new={new.label} decisions={args.decisions} phase={args.phase}")
    report = compare(old, new, decisions, args.phase)
    print("\n".join(report.lines))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
