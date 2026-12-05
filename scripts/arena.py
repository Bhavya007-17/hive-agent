#!/usr/bin/env python3
"""Arena file validator: arena/arena.<profile>.yaml, schema hive.arena.v1 (stdlib + PyYAML only).

The arena is the floor the cars drive on, in frame `arena`: origin at the south-west corner, x east,
y north, metres and radians (COMMON contract 3). The laptop arena exists only inside the emulator
(evidence: emulated); the desktop arena describes the real floor and may not be emulated. Zone and
route ids are Hive location ids. Points on an edge count as inside (walls, obstacles, blocks, boundary).

The desktop arena may leave real-world facts unknown: there, and only there, boundary, surfaces, colors and
boundary.wall_height_m may be null (B5: the generated arena of scripts/arena_desktop.py; the rule of the parked CAM
work). Every key stays required on both profiles: an unknown is written out, never left out.

    python3 scripts/arena.py lint [--root DIR]    validate every arena/arena.*.yaml; the active profile's must exist

Exit status: 0 ok, 1 refused / invalid, 2 usage error.
"""
import argparse
import math
import os
import re
import sys
from pathlib import Path

import fleet
from strict_yaml import StrictYamlError, load_yaml_strict

_AGENT_PACKAGE = str(Path(__file__).resolve().parent.parent / "hive_agent")
if _AGENT_PACKAGE not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, _AGENT_PACKAGE)
from hive_agent.teach import model as agent_sections  # noqa: E402

SCHEMA = "hive.arena.v1"
EVIDENCE = ("declared", "observed", "measured", "inferred", "emulated")
TOP_KEYS = ("schema", "profile", "evidence", "frame", "boundary", "surfaces", "colors", "walls", "obstacles",
            "blocks", "zones", "routes", "start_poses")
# The two optional sections the agent reads (hive_agent/hive_agent/teach/model.py validates them): the skills'
# thresholds and the taught regions. Everything else is the emulator's world (laptop) and never read by an agent.
AGENT_KEYS = ("perception", "teach")
FRAME = {"name": "arena", "origin": "south-west corner", "x": "east", "y": "north", "units": "m", "angles": "rad"}
BOUNDARY_KEYS = ("x_min", "y_min", "x_max", "y_max", "wall_height_m")
SURFACE_KEYS = ("floor_rgb", "background_rgb", "wall_rgb", "obstacle_rgb")
SURFACE_OPTIONAL = ("texture",)  # B3: the emulator's texture of the floor, walls and obstacles (cell_m, shade)
SECTIONS = ("walls", "obstacles", "blocks", "zones", "routes")
ITEM_KEYS = {
    "walls": ("id", "from", "to", "thickness_m", "height_m"),
    "blocks": ("id", "label", "color", "center", "yaw", "size_m", "mass_kg"),
    "zones": ("id", "rect"),
    "routes": ("id", "from", "to", "waypoints"),
}
OBSTACLE_KEYS = {
    "box": ("id", "shape", "center", "size", "yaw", "height_m"),
    "cylinder": ("id", "shape", "center", "radius_m", "height_m"),
}
OBSTACLE_OPTIONAL_KEYS = ("rgb",)
POSE_KEYS = ("x", "y", "yaw")
NULL_ON_DESKTOP = ("boundary", "surfaces", "colors")   # null = unknown, in arena.desktop.yaml only
SOLID_KINDS = {"walls": "wall", "obstacles": "obstacle", "blocks": "block"}
ID_PATTERN = r"[a-z][a-z0-9_]*"
_ID_RE = re.compile(ID_PATTERN)


class ArenaError(Exception):
    """An arena file that cannot be read or parsed."""


def load_arena(path):
    """Parse one arena file with the strict loader (duplicate keys refused). Raises ArenaError."""
    try:
        return load_yaml_strict(path)
    except StrictYamlError as exc:
        raise ArenaError(str(exc)) from exc


# ------------------------------------------------------------------------------ geometry


def _point_inside(point, boundary):
    return boundary["x_min"] <= point[0] <= boundary["x_max"] and boundary["y_min"] <= point[1] <= boundary["y_max"]


def _rect_contains(center, length, width, yaw, point):
    dx, dy = point[0] - center[0], point[1] - center[1]
    cos, sin = math.cos(yaw), math.sin(yaw)
    return abs(dx * cos + dy * sin) <= length / 2 and abs(-dx * sin + dy * cos) <= width / 2


def _wall_contains(wall, point):
    (ax, ay), (bx, by) = wall["from"], wall["to"]
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    px, py = point[0] - ax, point[1] - ay
    return 0 <= px * ux + py * uy <= length and abs(px * uy - py * ux) <= wall["thickness_m"] / 2


def _solid_contains(kind, item, point):
    if kind == "wall":
        return _wall_contains(item, point)
    if kind == "block":
        return _rect_contains(item["center"], item["size_m"], item["size_m"], item["yaw"], point)
    if item["shape"] == "cylinder":
        return math.dist(item["center"], point) <= item["radius_m"]
    return _rect_contains(item["center"], item["size"][0], item["size"][1], item["yaw"], point)


def _obstacle_inside(obstacle, boundary):
    """Whether an obstacle lies fully inside the boundary; a rotated box is judged by its bounding circle."""
    cx, cy = obstacle["center"]
    if obstacle["shape"] == "cylinder":
        hx = hy = obstacle["radius_m"]
    elif obstacle["yaw"] == 0:
        hx, hy = obstacle["size"][0] / 2, obstacle["size"][1] / 2
    else:
        hx = hy = math.hypot(obstacle["size"][0] / 2, obstacle["size"][1] / 2)
    return (boundary["x_min"] <= cx - hx and cx + hx <= boundary["x_max"]
            and boundary["y_min"] <= cy - hy and cy + hy <= boundary["y_max"])


# ---------------------------------------------------------------------------- validation


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_point(value):
    return isinstance(value, list) and len(value) == 2 and all(_is_number(c) for c in value)


def _is_rgb(value):
    return isinstance(value, list) and len(value) == 3 and all(
        isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in value)


def _type_name(value):
    return "null" if value is None else type(value).__name__


def _key_problems(where, mapping, required, optional=()):
    problems = [f"{where}: unknown key {k!r}" for k in sorted(set(mapping) - set(required + optional), key=str)]
    return problems + [f"{where}: missing key {k!r}" for k in required if k not in mapping]


def _positive(where, item, keys):
    return [f"{where}: {k} must be a number > 0, got {item[k]!r}" for k in keys
            if not (_is_number(item[k]) and item[k] > 0)]


def _inside(where, key, point, boundary):
    if not _is_point(point):
        return [f"{where}: {key} must be a point [x, y] of two finite numbers, got {point!r}"]
    if boundary is not None and not _point_inside(point, boundary):
        return [f"{where}: {key} {point!r} is not inside the boundary"]
    return []


def _header_problems(data, profile):
    problems = []
    if "schema" in data and data["schema"] != SCHEMA:
        problems.append(f"schema must be {SCHEMA!r}, got {data['schema']!r}")
    if "profile" in data and data["profile"] != profile:
        problems.append(f"profile must be {profile!r} in arena.{profile}.yaml, got {data['profile']!r}")
    evidence = data.get("evidence")
    if "evidence" in data and evidence not in EVIDENCE:
        problems.append(f"evidence must be one of {', '.join(EVIDENCE)}, got {evidence!r}")
    elif profile == "laptop" and "evidence" in data and evidence != "emulated":
        problems.append(f"evidence must be 'emulated' in arena.laptop.yaml (the laptop arena exists only inside "
                        f"the emulator), got {evidence!r}")
    elif profile == "desktop" and evidence == "emulated":
        problems.append("evidence must not be 'emulated' in arena.desktop.yaml (it describes the real floor); "
                        "use declared, observed, measured or inferred")
    if "frame" in data and data["frame"] != FRAME:
        problems.append(f"frame must be exactly {FRAME} (the emulator works in metres and radians from the "
                        f"south-west corner), got {data['frame']!r}")
    return problems


def _boundary(boundary, profile="laptop"):
    """(problems, the boundary when usable for geometry checks else None). On the desktop wall_height_m may be null
    (unknown)."""
    if not isinstance(boundary, dict):
        return [f"boundary must be a mapping with {', '.join(BOUNDARY_KEYS)}, got {_type_name(boundary)}"], None
    problems = _key_problems("boundary", boundary, BOUNDARY_KEYS)
    unknown = {"wall_height_m"} if profile == "desktop" and boundary.get("wall_height_m", 0) is None else set()
    problems += [f"boundary.{k} must be a finite number, got {boundary[k]!r}"
                 for k in BOUNDARY_KEYS if k in boundary and k not in unknown and not _is_number(boundary[k])]
    if problems:
        return problems, None
    problems = [f"boundary: {high} ({boundary[high]!r}) must be > {low} ({boundary[low]!r})"
                for low, high in (("x_min", "x_max"), ("y_min", "y_max")) if not boundary[high] > boundary[low]]
    if not unknown and not boundary["wall_height_m"] > 0:
        problems.append(f"boundary.wall_height_m must be > 0, got {boundary['wall_height_m']!r}")
    return problems, (None if problems else boundary)


def _surface_problems(surfaces):
    if not isinstance(surfaces, dict):
        return [f"surfaces must be a mapping with {', '.join(SURFACE_KEYS)}, got {_type_name(surfaces)}"]
    return _key_problems("surfaces", surfaces, SURFACE_KEYS, SURFACE_OPTIONAL) + [
        f"surfaces.{k} must be an rgb triple (3 integers 0..255), got {surfaces[k]!r}"
        for k in SURFACE_KEYS if k in surfaces and not _is_rgb(surfaces[k])] + _texture_problems(
        surfaces.get("texture"))


def _texture_problems(texture):
    """B3: surfaces.texture, optional: {cell_m > 0, 0 < shade < 1} (the emulator's surface texture)."""
    if texture is None:
        return []
    if not isinstance(texture, dict) or set(texture) != {"cell_m", "shade"}:
        return [f"surfaces.texture must be a mapping with exactly cell_m and shade, got {texture!r}"]
    problems = _positive("surfaces.texture", texture, ("cell_m", "shade"))
    if _is_number(texture["shade"]) and not texture["shade"] < 1:
        problems.append(f"surfaces.texture: shade must be < 1, got {texture['shade']!r}")
    return problems


def _colors(colors):
    """(problems, colour names)."""
    if not isinstance(colors, dict):
        return [f"colors must be a mapping of colour name -> rgb triple, got {_type_name(colors)}"], set()
    problems = [f"colors: name {name!r} must match ^{ID_PATTERN}$"
                for name in colors if not (isinstance(name, str) and _ID_RE.fullmatch(name))]
    problems += [f"colors[{name!r}] must be an rgb triple (3 integers 0..255), got {rgb!r}"
                 for name, rgb in colors.items() if not _is_rgb(rgb)]
    return problems, {name for name in colors if isinstance(name, str)}


def _item_key_problems(section, where, item):
    if section == "obstacles":
        shape = item.get("shape")
        if not (isinstance(shape, str) and shape in OBSTACLE_KEYS):
            return [f"{where}: shape must be 'box' or 'cylinder', got {shape!r}"]
        problems = [f"{p} for shape {shape}" for p in
                    _key_problems(where, item, OBSTACLE_KEYS[shape], OBSTACLE_OPTIONAL_KEYS)]
    else:
        problems = _key_problems(where, item, ITEM_KEYS[section])
    item_id = item.get("id")
    if "id" in item and not (isinstance(item_id, str) and _ID_RE.fullmatch(item_id)):
        problems.append(f"{where}: id must match ^{ID_PATTERN}$, got {item_id!r}")
    return problems


def _section_items(section, value):
    """(problems, [(label, item)] of the items whose keys and id are well-formed)."""
    if not isinstance(value, list):
        return [f"{section} must be a list, got {_type_name(value)}"], []
    problems, items = [], []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            problems.append(f"{section}[{index}] must be a mapping, got {_type_name(item)} {item!r}")
            continue
        item_id = item.get("id")
        where = f"{section}[{index}] ({item_id})" if isinstance(item_id, str) and _ID_RE.fullmatch(item_id) \
            else f"{section}[{index}]"
        key_problems = _item_key_problems(section, where, item)
        problems += key_problems
        items += [] if key_problems else [(where, item)]
    return problems, items


def _duplicate_id_problems(items):
    seen, problems = {}, []
    for section in SECTIONS:
        for where, item in items[section]:
            if item["id"] in seen:
                problems.append(f"{where}: duplicate id {item['id']!r} (also {seen[item['id']]})")
            else:
                seen = {**seen, item["id"]: where}
    return problems


def _wall_problems(where, wall, ctx):
    problems = _inside(where, "from", wall["from"], ctx["boundary"]) + _inside(where, "to", wall["to"], ctx["boundary"])
    if _is_point(wall["from"]) and _is_point(wall["to"]) and math.dist(wall["from"], wall["to"]) == 0:
        problems.append(f"{where}: length must be > 0 (from and to are the same point)")
    return problems + _positive(where, wall, ("thickness_m", "height_m"))


def _obstacle_problems(where, obstacle, ctx):
    problems = _inside(where, "center", obstacle["center"], None) + _positive(where, obstacle, ("height_m",))
    if "rgb" in obstacle and not _is_rgb(obstacle["rgb"]):
        problems.append(f"{where}: rgb must be an rgb triple (3 integers 0..255), got {obstacle['rgb']!r}")
    if obstacle["shape"] == "cylinder":
        problems += _positive(where, obstacle, ("radius_m",))
    else:
        size = obstacle["size"]
        if not (isinstance(size, list) and len(size) == 2 and all(_is_number(s) and s > 0 for s in size)):
            problems.append(f"{where}: size must be [length_x, width_y], two numbers > 0, got {size!r}")
        if not _is_number(obstacle["yaw"]):
            problems.append(f"{where}: yaw must be a finite number, got {obstacle['yaw']!r}")
    if not problems and ctx["boundary"] is not None and not _obstacle_inside(obstacle, ctx["boundary"]):
        problems.append(f"{where}: not fully inside the boundary (a rotated box is judged by its bounding circle)")
    return problems


def _block_problems(where, block, ctx):
    problems = []
    if not (isinstance(block["color"], str) and block["color"] in ctx["colors"]):
        known = ", ".join(sorted(ctx["colors"])) or "none"
        problems.append(f"{where}: color {block['color']!r} is not a key of colors ({known})")
    if not (isinstance(block["label"], str) and block["label"].strip()):
        problems.append(f"{where}: label must be a non-empty string, got {block['label']!r}")
    if not _is_number(block["yaw"]):
        problems.append(f"{where}: yaw must be a finite number, got {block['yaw']!r}")
    return problems + _positive(where, block, ("size_m", "mass_kg")) + _inside(
        where, "center", block["center"], ctx["boundary"])


def _zone_problems(where, zone, ctx):
    rect = zone["rect"]
    if not (isinstance(rect, list) and len(rect) == 4 and all(_is_number(v) for v in rect)
            and rect[2] > rect[0] and rect[3] > rect[1]):
        return [f"{where}: rect must be [x_min, y_min, x_max, y_max] of finite numbers with max > min, got {rect!r}"]
    boundary = ctx["boundary"]
    if boundary is not None and not (_point_inside(rect[:2], boundary) and _point_inside(rect[2:], boundary)):
        return [f"{where}: rect {rect!r} is not inside the boundary"]
    return []


def _route_problems(where, route, ctx):
    known = ", ".join(sorted(ctx["zones"])) or "none"
    problems = [f"{where}: {key} {route[key]!r} is not a zone id ({known})" for key in ("from", "to")
                if not (isinstance(route[key], str) and route[key] in ctx["zones"])]
    waypoints = route["waypoints"]
    if not (isinstance(waypoints, list) and len(waypoints) >= 2):
        return problems + [f"{where}: waypoints must be a list of at least 2 points [x, y], got {waypoints!r}"]
    return problems + [p for n, point in enumerate(waypoints)
                       for p in _inside(where, f"waypoints[{n}]", point, ctx["boundary"])]


SECTION_CHECKS = {"walls": _wall_problems, "obstacles": _obstacle_problems, "blocks": _block_problems,
                  "zones": _zone_problems, "routes": _route_problems}


def _start_pose_problems(poses, boundary, solids):
    if not isinstance(poses, dict):
        return [f"start_poses must be a mapping robot id -> {{x, y, yaw}}, got {_type_name(poses)}"]
    problems = []
    for robot_id, pose in poses.items():
        where = f"start_poses[{robot_id!r}]"
        if not (isinstance(robot_id, str) and _ID_RE.fullmatch(robot_id)):
            problems.append(f"start_poses: robot id {robot_id!r} must match ^{ID_PATTERN}$")
            continue
        if not isinstance(pose, dict):
            problems.append(f"{where} must be a mapping with x, y, yaw, got {_type_name(pose)}")
            continue
        pose_problems = _key_problems(where, pose, POSE_KEYS) + [
            f"{where}: {k} must be a finite number, got {pose[k]!r}" for k in POSE_KEYS
            if k in pose and not _is_number(pose[k])]
        if pose_problems:
            problems += pose_problems
            continue
        point = [pose["x"], pose["y"]]
        if boundary is not None and not _point_inside(point, boundary):
            problems.append(f"{where}: ({pose['x']}, {pose['y']}) is not inside the boundary")
        problems += [f"{where}: ({pose['x']}, {pose['y']}) is inside {kind} {item['id']!r}"
                     for kind, item in solids if _solid_contains(kind, item, point)]
    return problems


def _map_area_problems(perception, boundary):
    """Every map_area area lies inside the boundary (coverage counts cells inside the area: none may be outside)."""
    if perception.map_area is None:
        return []
    problems = []
    for area_id, box in perception.map_area.areas.items():
        where = f"perception.map_area.areas.{area_id}"
        if boundary is None:
            problems.append(f"{where}: cannot check it against the boundary (no usable boundary)")
        elif not (boundary["x_min"] <= box.x_min and box.x_max <= boundary["x_max"]
                  and boundary["y_min"] <= box.y_min and box.y_max <= boundary["y_max"]):
            problems.append(f"{where}: not inside the boundary ({box.as_dict()} vs x {boundary['x_min']}.."
                            f"{boundary['x_max']}, y {boundary['y_min']}..{boundary['y_max']})")
    return problems


def _agent_section_problems(data, profile, ids, robot_ids, boundary=None):
    """Problems of the optional perception / teach sections. ids: {"routes": route ids, "zones": zone ids};
    robot_ids: the fleet's robot ids, or None when they cannot be checked (then entries are reported); boundary:
    the usable boundary or None."""
    problems = []
    if "perception" in data:
        try:
            perception = agent_sections.parse_perception(data["perception"])
        except agent_sections.ArenaDataError as exc:
            problems.append(str(exc))
        else:
            problems += _map_area_problems(perception, boundary)
    if "teach" not in data:
        return problems
    if "perception" not in data:
        problems.append("teach needs a perception section (the thresholds its skills use)")
    try:
        teach = agent_sections.parse_teach(data["teach"], profile)
    except agent_sections.ArenaDataError as exc:
        return problems + [str(exc)]
    for kind, section, known, what in (("routes", teach.routes, ids["routes"], "route id"),
                                       ("areas", teach.areas, ids["zones"], "zone id"),
                                       ("places", teach.places, ids["zones"], "zone id")):
        for sid, robots in section.items():
            if sid not in known:
                problems.append(f"teach.{kind}.{sid}: not a {what} of this arena ({', '.join(sorted(known)) or 'none'})")
            for rid in robots:
                if robot_ids is None:
                    problems.append(f"teach.{kind}.{sid}.{rid}: cannot check the teach robot ids "
                                    f"(no fleet.{profile}.yaml)")
                elif rid not in robot_ids:
                    problems.append(f"teach.{kind}.{sid}.{rid}: not a robot of fleet.{profile}.yaml")
    for rid in teach.floors:   # teach.floors.<robot_id> (A11): no section id
        if robot_ids is None:
            problems.append(f"teach.floors.{rid}: cannot check the teach robot ids (no fleet.{profile}.yaml)")
        elif rid not in robot_ids:
            problems.append(f"teach.floors.{rid}: not a robot of fleet.{profile}.yaml")
    return problems


def validate_arena(data, profile, robot_ids=None):
    """List of human-readable problems with one arena file's data; empty when valid. robot_ids: the fleet's robot
    ids, needed only when the file has teach entries."""
    if profile not in fleet.PROFILES:
        raise ValueError(f"profile must be one of {fleet.PROFILES}, got {profile!r}")
    if not isinstance(data, dict):
        return [f"top level must be a mapping, got {_type_name(data)}"]
    problems = [f"unknown key {k!r} at top level" for k in sorted(set(data) - set(TOP_KEYS + AGENT_KEYS), key=str)]
    problems += [f"missing key {k!r} at top level" for k in TOP_KEYS if k not in data]
    problems += _header_problems(data, profile)
    given = {k for k in NULL_ON_DESKTOP if k in data and not (profile == "desktop" and data[k] is None)}
    boundary_problems, boundary = _boundary(data["boundary"], profile) if "boundary" in given else ([], None)
    color_problems, colors = _colors(data["colors"]) if "colors" in given else ([], set())
    problems += boundary_problems + color_problems
    if "surfaces" in given:
        problems += _surface_problems(data["surfaces"])
    items = {}
    for section in SECTIONS:
        section_problems, items[section] = _section_items(section, data[section]) if section in data else ([], [])
        problems += section_problems
    problems += _duplicate_id_problems(items)
    ctx = {"boundary": boundary, "colors": colors, "zones": {item["id"] for _, item in items["zones"]}}
    solids = []
    for section in SECTIONS:
        for where, item in items[section]:
            item_problems = SECTION_CHECKS[section](where, item, ctx)
            problems += item_problems
            solids += [(SOLID_KINDS[section], item)] if section in SOLID_KINDS and not item_problems else []
    if "start_poses" in data:
        problems += _start_pose_problems(data["start_poses"], boundary, solids)
    ids = {"routes": {item["id"] for _, item in items["routes"]}, "zones": ctx["zones"]}
    return problems + _agent_section_problems(data, profile, ids, robot_ids, boundary)


def fleet_robot_ids(root, profile):
    """The robot ids of fleet.<profile>.yaml, None when the file is missing or does not load."""
    path = Path(root) / f"fleet.{profile}.yaml"
    if not path.is_file():
        return None
    try:
        data = fleet.load_fleet(path)
    except fleet.FleetError:
        return None
    robots = data.get("robots") if isinstance(data, dict) else None
    return {r.get("id") for r in robots if isinstance(r, dict)} if isinstance(robots, list) else None


# ----------------------------------------------------------------------------------- CLI


def lint(root, environ):
    """(output lines, problem count) for every arena/arena.*.yaml; the active profile's file must exist."""
    root = Path(root)
    problems = []
    try:
        active = fleet.resolve_profile(environ, root / ".env")
    except fleet.FleetError as exc:
        active = None
        problems.append(("profile", str(exc)))
    for path in sorted((root / "arena").glob("arena.*.yaml")):
        profile, label = path.name[len("arena."):-len(".yaml")], f"arena/{path.name}"
        if profile not in fleet.PROFILES:
            problems.append((label, f"unknown profile {profile!r}; arena files are arena.laptop.yaml and "
                                    "arena.desktop.yaml"))
            continue
        try:
            data = load_arena(path)
        except ArenaError as exc:
            problems.append((label, str(exc)))
            continue
        problems += [(label, p) for p in validate_arena(data, profile, fleet_robot_ids(root, profile))]
    if active is not None and not (root / "arena" / f"arena.{active}.yaml").is_file():
        missing = f"missing; it is the active profile's arena (HIVE_FLEET={active})"
        problems.append((f"arena/arena.{active}.yaml", missing))
    out = [f"FAIL  {label}: {problem}" for label, problem in problems]
    out.append("ARENA LINT: OK" if not problems else f"ARENA LINT: FAIL ({len(problems)} problems)")
    return out, len(problems)


def _parser():
    root_help = "directory holding arena/ and .env (default: the repo root)"
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    parser = argparse.ArgumentParser(prog="arena.py", description="HIVE arena file validator.")
    parser.add_argument("--root", default=str(fleet.DEFAULT_ROOT), help=root_help)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("lint", parents=[common], help="validate every arena/arena.*.yaml")
    return parser


def main(argv=None, environ=None):
    args = _parser().parse_args(argv)
    lines, count = lint(Path(args.root), os.environ if environ is None else environ)
    print("\n".join(lines))
    return 0 if count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
