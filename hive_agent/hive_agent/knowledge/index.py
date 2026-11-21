"""The knowledge index of one robot: knowledge/index/<robot_id>.json (gitignored), built from the read-only cache.

    {"schema": "hive.knowledge-index.v1", "robot_id", "built_at": ISO-8601 Z,
     "repos": [{"name", "url", "commit", "role": car|dependency, "path"?, "note"?}],  # the fleet file's pins, copied
     "facts": [fact, ...], "chunks": [chunk, ...], "gaps": [str, ...]}

build_index refuses a checkout that is missing (run knowledge/fetch.py), dirty, or whose HEAD is not the fleet pin.
load_index refuses a missing, malformed or STALE index: a stale index is one whose repos (names, commits and paths)
differ from the robot's `repos` in fleet.<profile>.yaml. A repo's optional `path` (a repo-relative directory) limits
the robot's code to that subtree of the checkout: only it is extracted and chunked, paths stay repo-relative. Nothing here runs code from a car repo; git is only asked for
rev-parse HEAD and status.
"""
import copy
import datetime
import json
import os
import re
import subprocess
from pathlib import Path

import yaml

from .chunks import chunk_repo
from .errors import KnowledgeError
from .extract import extract_repo
from .facts import fact_problems

SCHEMA = "hive.knowledge-index.v1"
PROFILES = ("laptop", "desktop")
ROLES = ("car", "dependency")
REPO_KEYS = ("name", "url", "commit", "role", "path", "note")
CHUNK_KEYS = frozenset(("repo", "path", "line_start", "line_end", "kind", "symbol", "text"))
DOC_KEYS = ("schema", "robot_id", "built_at", "repos", "facts", "chunks", "gaps")
_ROBOT_ID_RE = re.compile(r"[a-z][a-z0-9_]*")
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_URL_RE = re.compile(r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9._~%/-]*)?")


# ----------------------------------------------------------------------------- profile, paths, fleet repos


def resolve_profile(environ, root):
    """HIVE_FLEET from the environment, else from <root>/.env. Never guessed: KnowledgeError when unset or bad."""
    value = environ.get("HIVE_FLEET")
    if value is None:
        env_file = Path(root) / ".env"
        try:
            for line in env_file.read_text(encoding="utf-8").splitlines():
                key, sep, rest = line.strip().partition("=")
                if sep and key.strip() == "HIVE_FLEET":
                    value = rest.strip().strip("'\"")
        except OSError:
            pass
    if value is None:
        raise KnowledgeError("HIVE_FLEET is not set (environment or .env): the profile is never guessed")
    if value not in PROFILES:
        raise KnowledgeError(f"HIVE_FLEET must be laptop or desktop, got {value!r}")
    return value


def check_robot_id(robot_id):
    if not (isinstance(robot_id, str) and _ROBOT_ID_RE.fullmatch(robot_id)):
        raise KnowledgeError(f"robot id must match ^{_ROBOT_ID_RE.pattern}$, got {robot_id!r}")
    return robot_id


def index_path(root, robot_id):
    return Path(root) / "knowledge" / "index" / f"{check_robot_id(robot_id)}.json"


def cache_path(root, robot_id, name):
    return Path(root) / "knowledge" / "cache" / check_robot_id(robot_id) / name


def repo_problems(entry, where):
    """Problems of one `repos` entry (fleet file or index document)."""
    if not isinstance(entry, dict):
        return [f"{where}: a repo entry must be a mapping, got {entry!r}"]
    problems = [f"{where}: unknown key {k!r} (allowed: {', '.join(REPO_KEYS)})" for k in entry if k not in REPO_KEYS]
    name = entry.get("name")
    if not (isinstance(name, str) and _NAME_RE.fullmatch(name) and ".." not in name):
        problems.append(f"{where}: name must match ^{_NAME_RE.pattern}$ without '..', got {name!r}")
    if not (isinstance(entry.get("url"), str) and _URL_RE.fullmatch(entry["url"])):
        problems.append(f"{where}: url must be an https URL, got {entry.get('url')!r}")
    if not (isinstance(entry.get("commit"), str) and _COMMIT_RE.fullmatch(entry["commit"])):
        problems.append(f"{where}: commit must be 40 lowercase hex digits, got {entry.get('commit')!r}")
    if entry.get("role") not in ROLES:
        problems.append(f"{where}: role must be car or dependency, got {entry.get('role')!r}")
    if "note" in entry and not (isinstance(entry["note"], str) and entry["note"].strip()):
        problems.append(f"{where}: note must be a non-empty string")
    if "path" in entry and not _is_subdir(entry["path"]):
        problems.append(f"{where}: path must be a repo-relative posix directory without empty, '.' or '..' parts, "
                        f"got {entry['path']!r}")
    return problems


def _is_subdir(path):
    return (isinstance(path, str) and "\\" not in path and not path.startswith("/")
            and all(part not in ("", ".", "..") for part in path.split("/")))


def _repos_problems(repos, where):
    if not isinstance(repos, list):
        return [f"{where}: repos must be a list ([] when no repo is known), got {repos!r}"]
    problems = [p for n, entry in enumerate(repos) for p in repo_problems(entry, f"{where} repos[{n}]")]
    names = [e.get("name") for e in repos if isinstance(e, dict)]
    problems += [f"{where}: repo name {n!r} is listed twice" for n in sorted({n for n in names if names.count(n) > 1},
                                                                             key=str)]
    return problems


def load_fleet_file(root, profile):
    if profile not in PROFILES:
        raise KnowledgeError(f"profile must be laptop or desktop (fleet.<profile>.yaml), got {profile!r}")
    path = Path(root) / f"fleet.{profile}.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise KnowledgeError(f"cannot read {path}: {exc}") from exc
    if not (isinstance(data, dict) and isinstance(data.get("robots"), list)):
        raise KnowledgeError(f"{path}: no robots list")
    return data


def fleet_robot_ids(root, profile):
    return [r["id"] for r in load_fleet_file(root, profile)["robots"] if isinstance(r, dict) and "id" in r]


def fleet_repos(root, profile, robot_id):
    """Copies of the robot's `repos` in fleet.<profile>.yaml ([] = no repo known). KnowledgeError when invalid."""
    robots = load_fleet_file(root, profile)["robots"]
    robot = next((r for r in robots if isinstance(r, dict) and r.get("id") == robot_id), None)
    if robot is None:
        raise KnowledgeError(f"unknown robot {robot_id!r}: not in fleet.{profile}.yaml")
    if "repos" not in robot:
        raise KnowledgeError(f"fleet.{profile}.yaml {robot_id}: no repos list (write repos: [] when none is known)")
    problems = _repos_problems(robot["repos"], f"fleet.{profile}.yaml {robot_id}")
    if problems:
        raise KnowledgeError("; ".join(problems))
    return copy.deepcopy(robot["repos"])


# ----------------------------------------------------------------------------------------- build / write


def _git(path, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=60, env=env)
    except (OSError, subprocess.SubprocessError) as exc:
        raise KnowledgeError(f"git {' '.join(args)} in {path}: {exc}") from exc
    if result.returncode != 0:
        raise KnowledgeError(f"git {' '.join(args)} in {path}: {' '.join(result.stderr.split())}")
    return result.stdout


def checkout_problem(root, robot_id, repo):
    """None when knowledge/cache/<robot_id>/<name> is a clean checkout at the pin, else what is wrong."""
    path = cache_path(root, robot_id, repo["name"])
    if not path.is_dir():
        return f"repo {repo['name']}: no checkout at {path}: run knowledge/fetch.py first"
    try:
        head = _git(path, "rev-parse", "HEAD").strip()
        dirty = _git(path, "status", "--porcelain", "--untracked-files=no").strip()
    except KnowledgeError as exc:
        return f"repo {repo['name']}: {exc}"
    if head != repo["commit"]:
        return (f"repo {repo['name']}: checkout {path} is at {head}, the fleet file pins {repo['commit']}: "
                "run knowledge/fetch.py --refresh")
    if dirty:
        return f"repo {repo['name']}: checkout {path} has local changes: run knowledge/fetch.py --refresh"
    if "path" in repo and not (path / repo["path"]).is_dir():
        return f"repo {repo['name']}: path {repo['path']} is not a directory of the checkout at {repo['commit']}"
    return None


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_index(root, robot_id, profile):
    """The index document of one robot from its cache. KnowledgeError when a checkout is missing or not at the pin."""
    repos = fleet_repos(root, profile, robot_id)
    doc = {"schema": SCHEMA, "robot_id": robot_id, "built_at": _now(), "repos": repos, "facts": [], "chunks": [],
           "gaps": []}
    if not repos:
        return {**doc, "gaps": [f"no repo listed for this robot in fleet.{profile}.yaml: empty index"]}
    problems = [p for p in (checkout_problem(root, robot_id, r) for r in repos) if p]
    if problems:
        raise KnowledgeError(f"cannot index {robot_id}: " + "; ".join(problems))
    facts, chunks, gaps = [], [], []
    for repo in repos:
        path = cache_path(root, robot_id, repo["name"])
        found, repo_gaps = extract_repo(path, repo["name"], repo["commit"], repo.get("path"))
        facts += found
        chunks += chunk_repo(path, repo["name"], repo.get("path"))
        gaps += [f"{repo['name']}: {g}" for g in repo_gaps]
    return {**doc, "facts": facts, "chunks": chunks, "gaps": gaps}


def write_index(root, doc):
    """Write a valid document to knowledge/index/<robot_id>.json (atomically); returns the path."""
    problems = document_problems(doc, doc.get("robot_id") if isinstance(doc, dict) else None)
    if problems:
        raise KnowledgeError("refusing to write an invalid index: " + "; ".join(problems[:5]))
    path = index_path(root, doc["robot_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


# ----------------------------------------------------------------------------------------------- load


def _chunk_problem(n, chunk):
    if not (isinstance(chunk, dict) and set(chunk) == CHUNK_KEYS):
        return f"chunks[{n}]: a chunk must have exactly the keys {sorted(CHUNK_KEYS)}"
    if not (isinstance(chunk["line_start"], int) and isinstance(chunk["line_end"], int)
            and 1 <= chunk["line_start"] <= chunk["line_end"] and isinstance(chunk["text"], str)):
        return f"chunks[{n}]: bad lines or text"
    return None


def document_problems(doc, robot_id):
    """Problems of an index document (structure, facts contract, facts and chunks bound to the listed repos)."""
    if not isinstance(doc, dict):
        return ["the index is not a JSON object"]
    missing = [k for k in DOC_KEYS if k not in doc]
    if missing:
        return [f"missing keys: {', '.join(missing)} (facts, chunks and gaps are lists)"]
    problems = []
    if doc["schema"] != SCHEMA:
        problems.append(f"schema must be {SCHEMA}, got {doc['schema']!r}")
    if doc["robot_id"] != robot_id:
        problems.append(f"robot_id is {doc['robot_id']!r}, expected {robot_id!r}")
    problems += _repos_problems(doc["repos"], "index")
    for key in ("facts", "chunks", "gaps"):
        if not isinstance(doc[key], list):
            problems.append(f"{key} must be a list")
    if problems:
        return problems
    pins = {r["name"]: r["commit"] for r in doc["repos"]}
    if not all(isinstance(g, str) for g in doc["gaps"]):
        problems.append("gaps must be strings")
    for n, fact in enumerate(doc["facts"]):
        found = fact_problems(fact)
        if found:
            problems += [f"facts[{n}]: {p}" for p in found]
            continue
        src = fact["source"]
        if src["repo"] not in pins:
            problems.append(f"facts[{n}] {fact['key']}: repo {src['repo']!r} is not in the index's repos")
        elif src["commit"] != pins[src["repo"]]:
            problems.append(f"facts[{n}] {fact['key']}: commit {src['commit']} is not the indexed commit "
                            f"{pins[src['repo']]} of {src['repo']}")
    keys = [f.get("key") for f in doc["facts"] if isinstance(f, dict)]
    if len(keys) != len(set(keys)):
        problems.append("fact keys must be unique")
    for n, chunk in enumerate(doc["chunks"]):
        problem = _chunk_problem(n, chunk)
        if problem is None and chunk["repo"] not in pins:
            problem = f"chunks[{n}]: repo {chunk['repo']!r} is not in the index's repos"
        problems += [problem] if problem else []
    return problems


def stale_problems(doc, pinned, profile):
    """Differences between the indexed repos and the fleet file's pins (empty: fresh)."""
    indexed = {r["name"]: r["commit"] for r in doc["repos"]}
    wanted = {r["name"]: r["commit"] for r in pinned}
    paths = {r["name"]: r.get("path") for r in doc["repos"]}
    wanted_paths = {r["name"]: r.get("path") for r in pinned}
    out = []
    for name in sorted(set(indexed) | set(wanted)):
        if name not in wanted:
            out.append(f"repo {name} at {indexed[name]} is in the index but no longer in fleet.{profile}.yaml")
        elif name not in indexed:
            out.append(f"repo {name} pinned at {wanted[name]} in fleet.{profile}.yaml is not in the index")
        elif indexed[name] != wanted[name]:
            out.append(f"repo {name} indexed at {indexed[name]}, fleet.{profile}.yaml pins {wanted[name]}")
        elif paths[name] != wanted_paths[name]:
            out.append(f"repo {name} indexed with path {paths[name]!r}, fleet.{profile}.yaml has path "
                       f"{wanted_paths[name]!r}")
    return out


def load_index(root, robot_id, profile):
    """The robot's index document. KnowledgeError when it is missing, malformed or stale (never served then)."""
    path = index_path(root, robot_id)
    if not path.is_file():
        raise KnowledgeError(f"no index for {robot_id} at {path}: run hive-agent index {robot_id}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KnowledgeError(f"{path} is not readable JSON: {exc}") from exc
    problems = document_problems(doc, robot_id)
    if problems:
        raise KnowledgeError(f"malformed index {path}: " + "; ".join(problems[:5]))
    stale = stale_problems(doc, fleet_repos(root, profile, robot_id), profile)
    if stale:
        raise KnowledgeError(f"stale index for {robot_id} ({path}): " + "; ".join(stale) +
                             f"; rebuild it: hive-agent index {robot_id}")
    return doc
