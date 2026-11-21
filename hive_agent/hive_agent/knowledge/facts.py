"""Facts extracted from a car repo: the shared contract (Phase A3) and helpers that build and check them.

    {"key": str, "value": str | int | float | bool | list[str] | None, "class": "declared" | "inferred" | "unresolved",
     "source": {"repo", "commit" (40 hex), "path" (repo-relative posix), "line_start", "line_end",
                "method": "ast" | "xml" | "regex" | "yaml"},
     "note": str}            # required for inferred and unresolved, optional for declared

value is null exactly when the class is unresolved: a value the extractor cannot resolve statically is never guessed.
Two facts with the same key in one repo: the later ones get the suffix "@<line_start>" (unique_keys).
Extractors build facts without repo / commit (make_fact); extract.extract_repo binds them (bind).
"""
import math
import re

CLASSES = ("declared", "inferred", "unresolved")
METHODS = ("ast", "xml", "regex", "yaml")
FACT_KEYS = ("key", "value", "class", "source", "note")
SOURCE_KEYS = ("repo", "commit", "path", "line_start", "line_end", "method")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def make_fact(key, value, cls, path, lines, method, note=None):
    """A new fact without repo / commit (an extractor's output); lines = (line_start, line_end)."""
    fact = {"key": key, "value": value, "class": cls,
            "source": {"path": path, "line_start": lines[0], "line_end": lines[1], "method": method}}
    return {**fact, "note": note} if note is not None else fact


def unresolved(key, path, lines, method, note):
    """A fact whose value cannot be resolved statically: value null, the note says why."""
    return make_fact(key, None, "unresolved", path, lines, method, note)


def bind(facts, repo, commit):
    """New facts with source.repo and source.commit filled in."""
    return [{**f, "source": {"repo": repo, "commit": commit, **f["source"]}} for f in facts]


def unique_keys(facts):
    """New facts in the same order; a key seen before gets the suffix @<line_start> (then @<line_start>.<n>)."""
    seen, out = set(), []
    for fact in facts:
        key = fact["key"]
        if key in seen:
            base = f"{key}@{fact['source']['line_start']}"
            key, n = base, 2
            while key in seen:
                key, n = f"{base}.{n}", n + 1
        seen.add(key)
        out.append({**fact, "key": key})
    return out


def _value_problem(value):
    if value is None or isinstance(value, (str, bool, int)):
        return None
    if isinstance(value, float):
        return None if math.isfinite(value) else f"value must be finite, got {value!r}"
    if isinstance(value, list):
        return None if all(isinstance(v, str) for v in value) else f"value list must hold strings only, got {value!r}"
    return f"value must be str, int, float, bool, list[str] or null, got {type(value).__name__} {value!r}"


def _is_line(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _path_problem(path):
    if not isinstance(path, str) or not path or path.startswith("/") or "\\" in path:
        return f"source.path must be a repo-relative posix path, got {path!r}"
    if any(part in ("", ".", "..") for part in path.split("/")):
        return f"source.path must be a repo-relative posix path without empty, '.' or '..' parts, got {path!r}"
    return None


def _source_problems(source):
    if not isinstance(source, dict):
        return [f"source must be a mapping, got {source!r}"]
    problems = [f"source: unknown key {k!r}" for k in sorted(set(source) - set(SOURCE_KEYS), key=str)]
    problems += [f"source: missing key {k!r}" for k in SOURCE_KEYS if k not in source]
    if "repo" in source and not (isinstance(source["repo"], str) and source["repo"]):
        problems.append(f"source.repo must be a non-empty string, got {source['repo']!r}")
    if "commit" in source and not (isinstance(source["commit"], str) and _COMMIT_RE.fullmatch(source["commit"])):
        problems.append(f"source.commit must be 40 lowercase hex digits, got {source['commit']!r}")
    if "path" in source:
        problems += [p for p in [_path_problem(source["path"])] if p]
    start, end = source.get("line_start"), source.get("line_end")
    for name, value in (("line_start", start), ("line_end", end)):
        if name in source and not _is_line(value):
            problems.append(f"source.{name} must be an integer >= 1, got {value!r}")
    if _is_line(start) and _is_line(end) and end < start:
        problems.append(f"source.line_end {end} is before line_start {start}")
    if "method" in source and source["method"] not in METHODS:
        problems.append(f"source.method must be one of {', '.join(METHODS)}, got {source['method']!r}")
    return problems


def fact_problems(fact):
    """Human-readable contract violations of one fact; empty when it is a valid fact."""
    if not isinstance(fact, dict):
        return [f"a fact must be a mapping, got {type(fact).__name__}"]
    problems = [f"unknown key {k!r}" for k in sorted(set(fact) - set(FACT_KEYS), key=str)]
    problems += [f"missing key {k!r}" for k in FACT_KEYS[:4] if k not in fact]
    key = fact.get("key")
    if "key" in fact and not (isinstance(key, str) and key.strip() and not _CONTROL_RE.search(key)):
        problems.append(f"key must be a non-empty single-line string, got {key!r}")
    cls = fact.get("class")
    if "class" in fact and cls not in CLASSES:
        problems.append(f"class must be one of {', '.join(CLASSES)}, got {cls!r}")
    if "value" in fact:
        value = fact["value"]
        problems += [p for p in [_value_problem(value)] if p]
        if value is None and cls in ("declared", "inferred"):
            problems.append(f"value null is only allowed for class unresolved, class is {cls}")
        if value is not None and cls == "unresolved":
            problems.append(f"class unresolved must have value null, got {value!r}")
    note = fact.get("note")
    if "note" in fact and not (isinstance(note, str) and note.strip()):
        problems.append(f"note must be a non-empty string, got {note!r}")
    if cls in ("inferred", "unresolved") and "note" not in fact:
        problems.append(f"class {cls} needs a note saying why")
    if "source" in fact:
        problems += _source_problems(fact["source"])
    return problems
