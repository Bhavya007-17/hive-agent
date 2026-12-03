"""The agent's view of arena/arena.<profile>.yaml, and the one writer of its `teach` block.

load_view returns only `perception` and `teach` (model.py); the rest of the file (on the laptop: the emulator's
world) is parsed by the YAML loader and dropped, never handed to a skill. write_entry (and write_floor, which also
gates a floor teach on perception.floor, and write_approach, gated on perception.approach_object) adds or replaces
one teach entry: it rewrites only the file's `teach:` block, which must be the last top-level section (it is appended when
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

SECTION_KINDS = ("routes", "areas", "places")   # teach.<kind>.<section_id>.<robot_id>; floors are teach.floors.<robot_id>
ROBOT_KINDS = ("floors", "approaches")   # teach.<kind>.<robot_id>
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
    if kind not in SECTION_KINDS:
        raise ValueError(f"kind must be one of {', '.join(SECTION_KINDS)}, got {kind!r}")

    def change(teach):
        teach[kind].setdefault(section_id, {})[robot_id] = entry

    return _write(root, profile, change)


def write_floor(root, profile, robot_id, entry):
    """Add or replace teach.floors.<robot_id> = entry (A11). Besides validating, it is refused (file untouched)
    when the profile has no perception.floor, when the entry has fewer than perception.floor.min_marks marks, or
    when its RMS reprojection error is above perception.floor.max_reprojection_px."""

    def change(teach):
        teach["floors"][robot_id] = entry

    def gate(parsed, perception):
        policy, taught = perception.floor, parsed.floor(robot_id)
        if policy is None:
            raise model.ArenaDataError(f"no perception.floor on the {profile} profile: a floor teach is not ready "
                                       f"(add the acceptance thresholds first)")
        if len(taught.marks) < policy.min_marks:
            raise model.ArenaDataError(f"{len(taught.marks)} marks, perception.floor.min_marks is "
                                       f"{policy.min_marks}: place more marks")
        if taught.rms_px > policy.max_reprojection_px:
            worst = max(range(len(taught.marks)), key=lambda i: _residual(taught, i))
            raise model.ArenaDataError(
                f"RMS {taught.rms_px:.2f} px above perception.floor.max_reprojection_px "
                f"{policy.max_reprojection_px:g}: a typed coordinate is likely wrong (largest residual at mark "
                f"{worst + 1}, typed {list(taught.marks[worst].xy_m)})")

    return _write(root, profile, change, gate)


def write_approach(root, profile, robot_id, entry):
    """Add or replace teach.approaches.<robot_id> = entry (A13). Besides validating, it is refused (file untouched)
    when the profile has no perception.approach_object, when the label has no colour profile here, or when the stop
    row leaves fewer than stop_tol_past_px + 1 rows below it (a stop past it could not be seen to be past)."""

    def change(teach):
        teach["approaches"][robot_id] = entry

    def gate(parsed, perception):
        policy, taught = perception.approach_object, parsed.approach(robot_id)
        if policy is None:
            raise model.ArenaDataError(f"no perception.approach_object on the {profile} profile: an approach teach is "
                                       f"not ready (add the approach thresholds first)")
        if perception.inspect_area.profile_for(taught.label) is None:
            raise model.ArenaDataError(f"label {taught.label} has no colour profile in perception.inspect_area")
        room = taught.image.height - 1 - taught.stop_row
        if room < policy.stop_tol_past_px + 1:
            raise model.ArenaDataError(
                f"the stop row {taught.stop_row} is {room} rows above the frame's last row, under "
                f"perception.approach_object.stop_tol_past_px {policy.stop_tol_past_px:g} + 1: a stop past it could "
                f"not be verified (teach a longer standoff)")

    return _write(root, profile, change, gate)


def _residual(taught, i):
    from hive_agent.skills import floor
    _, residuals = floor.reprojection(taught.h_px_to_m, [m.px for m in taught.marks], [m.xy_m for m in taught.marks])
    return residuals[i]


def _write(root, profile, change, gate=None):
    path = arena_path(root, profile)
    data = _load(path)
    raw = data.get("teach") or {}
    teach = {k: {sid: dict(robots) for sid, robots in (raw.get(k) or {}).items()} for k in SECTION_KINDS}
    for kind in ROBOT_KINDS:
        teach[kind] = dict(raw.get(kind) or {})
    change(teach)
    parsed = model.parse_teach(teach, profile)  # refuses a bad entry before anything is written
    if "perception" not in data:
        raise model.ArenaDataError(f"{path.name}: no perception section; add it before teaching")
    perception = model.parse_perception(data["perception"])
    if gate is not None:
        gate(parsed, perception)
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
