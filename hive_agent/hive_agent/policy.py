"""arena/policy.yaml (hive.policy.v1): every mission number that is a choice of ours, not a property of a robot.

Rules v2.0, rule 8 (Phase B0): every value is declared, observed, self_measured or policy. A policy value is a
margin or a budget we chose. It lives in this one file, read on both profiles, each entry with one line of why,
and it is labelled policy wherever it is used (a body fact of class policy names its key; hive_agent.body.loader
checks the key exists here and the values agree).

    schema: hive.policy.v1
    policy:
      <group>:
        <name>: {value: <finite number>, why: "<one line>"}
        <group>: {...}

A key is the dotted path of an entry (mission.time_budget_s). Groups nest; an entry is a mapping with exactly
value and why, and sits inside at least one group. Strict: a duplicate key, an unknown top-level key, an empty
group, a name that is not [a-z][a-z0-9_]*, a value that is not a finite number (a bool is not a number) and a why
that is blank or spans lines are refused, every problem at once.

    from hive_agent.policy import load_policy, policy_path, PolicyError
    policy = load_policy(policy_path(root))      # raises PolicyError
    policy.value("mission.time_budget_s")        # 300; KeyError for a key the file does not hold
"""
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from .body.strict_yaml import StrictYamlError, load_yaml_strict

SCHEMA = "hive.policy.v1"
TOP_KEYS = ("schema", "policy")
ENTRY_KEYS = ("value", "why")
NAME_PATTERN = r"[a-z][a-z0-9_]*"
KEY_PATTERN = rf"{NAME_PATTERN}(?:\.{NAME_PATTERN})+"  # a dotted key: at least a group and an entry name
_NAME_RE = re.compile(NAME_PATTERN)


class PolicyError(Exception):
    """A policy file that must not be used. str() says why; problems holds every problem found."""

    def __init__(self, message, problems=()):
        super().__init__(message)
        self.problems = tuple(problems)


@dataclass(frozen=True)
class Entry:
    value: int | float
    why: str


@dataclass(frozen=True)
class Policy:
    """A validated policy file: entries by dotted key, in file order."""

    path: str
    entries: Mapping[str, Entry]

    def __contains__(self, key):
        return key in self.entries

    def keys(self):
        return tuple(self.entries)

    def _entry(self, key):
        if key not in self.entries:
            raise KeyError(f"no policy key {key!r} in {self.path}")
        return self.entries[key]

    def value(self, key):
        return self._entry(key).value

    def why(self, key):
        return self._entry(key).why


def policy_path(root):
    """The one policy file of a repo root, the same on both profiles."""
    return Path(root) / "arena" / "policy.yaml"


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _is_number(value):
    return (isinstance(value, int) and not isinstance(value, bool)) or (isinstance(value, float)
                                                                       and math.isfinite(value))


def _entry_problems(where, node):
    problems = [f"{where}: unknown key {key!r} (allowed: value, why)" for key in node if key not in ENTRY_KEYS]
    problems += [f"{where}: missing key {key!r}" for key in ENTRY_KEYS if key not in node]
    if "value" in node and not _is_number(node["value"]):
        problems.append(f"{where}: value must be a finite number, got {_type_name(node['value'])} {node['value']!r}")
    why = node.get("why")
    if "why" in node and not (isinstance(why, str) and why.strip() and "\n" not in why.strip()):
        problems.append(f"{where}: why must be one line of text, got {why!r}")
    return problems


def _walk(node, path):
    """(entries {dotted key: Entry}, problems) of one group of the policy mapping."""
    where = ".".join(("policy",) + path)
    if not isinstance(node, dict) or not node:
        return {}, [f"{where} must be a non-empty mapping of groups and entries, got {node!r}"]
    entries, problems = {}, []
    for name, child in node.items():
        if not (isinstance(name, str) and _NAME_RE.fullmatch(name)):
            problems.append(f"{where}: name {name!r} must match ^{NAME_PATTERN}$")
            continue
        child_path, child_where = path + (name,), f"{where}.{name}"
        if not isinstance(child, dict):
            problems.append(f"{child_where} must be an entry {{value, why}} or a group, got {_type_name(child)} "
                            f"{child!r}")
        elif set(child) & set(ENTRY_KEYS):
            found = _entry_problems(child_where, child)
            if not path:
                found = [f"{child_where}: an entry needs a group (policy.<group>.<name>)"] + found
            problems += found
            if not found:
                entries[".".join(child_path)] = Entry(value=child["value"], why=child["why"].strip())
        else:
            sub, found = _walk(child, child_path)
            entries.update(sub)
            problems += found
    return entries, problems


def policy_problems(data):
    """(entries, problems) of a parsed policy file; entries holds the valid ones."""
    if not isinstance(data, dict):
        return {}, [f"top level must be a mapping, got {_type_name(data)}"]
    problems = [f"unknown key {key!r} at top level" for key in data if key not in TOP_KEYS]
    problems += [f"missing key {key!r} at top level" for key in TOP_KEYS if key not in data]
    if "schema" in data and data["schema"] != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {data['schema']!r}")
    entries = {}
    if "policy" in data:
        entries, found = _walk(data["policy"], ())
        problems += found
    return entries, problems


def load_policy(path):
    """The Policy of one file. Raises PolicyError naming every problem."""
    path = Path(path)
    try:
        data = load_yaml_strict(path)
    except StrictYamlError as exc:
        raise PolicyError(f"{path}: {exc}", [str(exc)]) from exc
    entries, problems = policy_problems(data)
    if problems:
        raise PolicyError(f"{path}: the policy file is refused ({len(problems)} problems): " + "; ".join(problems),
                          problems)
    return Policy(path=str(path), entries=MappingProxyType(dict(entries)))
