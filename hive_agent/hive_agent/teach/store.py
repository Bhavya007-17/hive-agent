"""The agent's view of arena/arena.<profile>.yaml, and the one writer of its `teach` block.

load_view returns only `perception` and `teach` (model.py); the rest of the file (on the laptop: the emulator's
world) is parsed by the YAML loader and dropped, never handed to a skill. write_entry adds or replaces one teach
entry: it rewrites only the file's `teach:` block, which must be the last top-level section (it is appended when
absent), so comments and every other line stay byte for byte. The new file is validated before it replaces the
old one; a refused entry leaves the file as it was."""
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from hive_agent.body.strict_yaml import StrictYamlError, load_yaml_strict

from . import model

KINDS = ("routes", "areas", "places")
_TOP_KEY = re.compile(r"^[^\s#][^:]*:")
_HEADER = "# ---- teach: written by `hive-agent teach` (hive_agent/hive_agent/teach/cli.py); do not edit by hand.\n"


@dataclass(frozen=True)
class ArenaView:
    profile: str
    path: Path
    sha256: str
    perception: model.Perception
    teach: model.Teach


def arena_path(root, profile):
    return Path(root) / "arena" / f"arena.{profile}.yaml"


def _load(path):
    if not path.is_file():
        raise model.ArenaDataError(f"no arena file {path}")
    try:
        data = load_yaml_strict(path)
    except StrictYamlError as exc:
        raise model.ArenaDataError(str(exc)) from None
    if not isinstance(data, dict):
        raise model.ArenaDataError(f"{path.name}: the top level is not a mapping")
    return data


def load_view(root, profile):
    """The ArenaView of the profile's arena file. ArenaDataError when the file is missing, has no valid perception
    section, or holds a teach entry that does not validate for this profile."""
    path = arena_path(root, profile)
    data = _load(path)
    if "perception" not in data:
        raise model.ArenaDataError(f"{path.name}: no perception section (the skills' thresholds)")
    perception = model.parse_perception(data["perception"])
    teach = model.parse_teach(data.get("teach"), profile)
    return ArenaView(profile, path, hashlib.sha256(path.read_bytes()).hexdigest(), perception, teach)


def _teach_start(lines):
    """Index of the `teach:` line, None when absent. ArenaDataError when another top-level key follows it."""
    start = next((i for i, line in enumerate(lines) if line.startswith("teach:")), None)
    if start is None:
        return None
    later = [line for line in lines[start + 1:] if _TOP_KEY.match(line)]
    if later:
        raise model.ArenaDataError(f"`teach:` must be the last top-level section (found {later[0].strip()!r} after "
                                   f"it): move it to the end of the file")
    while start > 0 and lines[start - 1] == _HEADER:
        start -= 1
    return start


def write_entry(root, profile, kind, section_id, robot_id, entry):
    """Add or replace teach.<kind>.<section_id>.<robot_id> = entry (a mapping) in the profile's arena file.
    Returns the file path. ArenaDataError (file untouched) when the result would not validate."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
    path = arena_path(root, profile)
    data = _load(path)
    teach = data.get("teach") or {}
    teach = {k: {sid: dict(robots) for sid, robots in (teach.get(k) or {}).items()} for k in KINDS}
    teach[kind].setdefault(section_id, {})[robot_id] = entry
    parsed = model.parse_teach(teach, profile)  # refuses a bad entry before anything is written
    if "perception" not in data:
        raise model.ArenaDataError(f"{path.name}: no perception section; add it before teaching")
    model.parse_perception(data["perception"])
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    start = _teach_start(lines)
    head = "".join(lines if start is None else lines[:start])
    if head and not head.endswith("\n"):
        head += "\n"
    block = yaml.safe_dump({"teach": parsed.model_dump(mode="json")}, sort_keys=True, default_flow_style=None,
                           width=120, allow_unicode=False)
    tmp = path.with_suffix(".yaml.tmp")
    tmp.write_text(head + _HEADER + block, encoding="utf-8")
    try:
        check = load_yaml_strict(tmp)
        model.parse_teach(check.get("teach"), profile)
        if {k: v for k, v in check.items() if k != "teach"} != {k: v for k, v in data.items() if k != "teach"}:
            raise model.ArenaDataError("rewriting the teach block changed another section (refused)")
    except (StrictYamlError, model.ArenaDataError) as exc:
        tmp.unlink(missing_ok=True)
        raise model.ArenaDataError(f"the rewritten arena file does not validate: {exc}") from None
    os.replace(tmp, path)
    return path
