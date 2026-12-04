"""The emulated world of the laptop's stand-in cars (pure Python, no ROS).

A World holds the cars of an emulator config (COMMON contract 1), the arena (contract 3) and their state:

- the ESP holds the last valid serial command until the next one, forever (motor_logic.ino:42-57);
- each wheel follows the emulated dead-band speed model with a first-order lag (drive.py);
- cars stop at the boundary, walls, obstacles and other cars without tunnelling (sub-steps in which no
  point of a car moves more than 5 mm); free blocks are pushed; a car with a gripper can hold a block.

Every value read from the config goes through one helper that raises ConfigError naming the car and the
key when the fact is missing or null: unknown never becomes a number. The ROS layer calls the public
methods from several threads; one re-entrant lock guards all of them and scene() / truth() return
independent snapshots. All of this is emulator truth; it reaches agents only as emulated sensor data.
"""
from __future__ import annotations

import copy
import functools
import math
import re
import threading
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Dict, Optional, Tuple

from hive_car_emulator.drive import MotorParams, SerialCommand, esp_apply, integrate, lag, lag_mean, wheel_target_speed
from hive_car_emulator.geometry import (
    circle_inside_rect,
    circles_overlap,
    compose,
    polygon_circle_overlap,
    polygon_inside_rect,
    polygons_overlap,
    rect_polygon,
    relative,
    separation_vector,
    wrap_angle,
)
from hive_car_emulator.scene import Cylinder, Point, Pose2D, Prism, Rgb, Scene

CONFIG_SCHEMA = "hive.emulator-config.v1"
ARENA_SCHEMA = "hive.arena.v1"
TRUTH_SCHEMA = "hive.emulator-truth.v1"
FEATURES = ("lidar", "camera", "depth", "gripper")
MOTORS_OFF = SerialCommand(left_pwm=0, left_dir=1, right_pwm=0, right_dir=1)
MAX_SUBSTEP_TRAVEL_M = 0.005
BOUNDARY_WALL_THICKNESS_M = 0.02
BOUNDARY_WALL_IDS = ("boundary_south", "boundary_north", "boundary_west", "boundary_east")
# A block pushed out of a rotating car is left this far clear of it: far above float rounding.
PUSH_MARGIN_M = 1e-9
# Simulated time is a sum of dt values; a gripper command due "now" still fires despite rounding.
TIME_TOLERANCE_S = 1e-9

ID_RE = re.compile(r"[a-z][a-z0-9_]*")
WALL_KEYS = ("id", "from", "to", "thickness_m", "height_m")
OBSTACLE_KEYS = {
    "box": ("id", "shape", "center", "size", "yaw", "height_m"),
    "cylinder": ("id", "shape", "center", "radius_m", "height_m"),
}
BLOCK_KEYS = ("id", "label", "color", "center", "yaw", "size_m", "mass_kg")


class ConfigError(Exception):
    """The emulator config cannot build a world: a fact is missing, null or unusable, or the arena is."""


# ------------------------------------------------------------------------------------- value checks


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value, what: str) -> float:
    if not _is_number(value):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return float(value)


def _positive(value, what: str) -> float:
    number = _number(value, what)
    if not number > 0:
        raise ValueError(f"{what} must be > 0, got {value!r}")
    return number


def _point(value, what: str) -> Point:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{what} must be [x, y], got {value!r}")
    return (_number(value[0], what), _number(value[1], what))


def _rgb(value, what: str) -> Rgb:
    ok = isinstance(value, (list, tuple)) and len(value) == 3
    if not (ok and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in value)):
        raise ValueError(f"{what} must be 3 integers 0..255, got {value!r}")
    return tuple(value)


def _ident(value, what: str) -> str:
    if not isinstance(value, str) or not ID_RE.fullmatch(value):
        raise ValueError(f"{what} id must match ^[a-z][a-z0-9_]*$, got {value!r}")
    return value


def _check_keys(spec, required, optional, what: str) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"{what} must be a mapping, got {type(spec).__name__}")
    unknown = sorted(set(spec) - set(required) - set(optional), key=str)
    missing = [key for key in required if key not in spec]
    if unknown or missing:
        raise ValueError(f"{what} {spec.get('id')!r}: unknown keys {unknown}, missing keys {missing}")


# ------------------------------------------------------------------------------------- shapes, solids


@dataclass(frozen=True)
class _Shape:
    """A footprint: a convex counter-clockwise polygon, or a circle (center, radius)."""

    polygon: Optional[Tuple[Point, ...]] = None
    circle: Optional[Tuple[Point, float]] = None


def _overlap(a: _Shape, b: _Shape) -> bool:
    if a.polygon is not None and b.polygon is not None:
        return polygons_overlap(a.polygon, b.polygon)
    if a.polygon is not None:
        return polygon_circle_overlap(a.polygon, *b.circle)
    if b.polygon is not None:
        return polygon_circle_overlap(b.polygon, *a.circle)
    return circles_overlap(*a.circle, *b.circle)


def _inside(shape: _Shape, boundary: Tuple[float, float, float, float]) -> bool:
    if shape.polygon is not None:
        return polygon_inside_rect(shape.polygon, *boundary)
    return circle_inside_rect(*shape.circle, *boundary)


@dataclass(frozen=True)
class _Solid:
    """A static solid: an interior wall or an obstacle."""

    kind: str  # "wall" or "obstacle"
    ident: str
    shape: _Shape
    height_m: float
    rgb: Rgb

    def scene_solid(self):
        if self.shape.polygon is not None:
            return Prism(self.kind, self.ident, self.shape.polygon, 0.0, self.height_m, self.rgb)
        center, radius = self.shape.circle
        return Cylinder(self.kind, self.ident, center, radius, 0.0, self.height_m, self.rgb)


@dataclass(frozen=True)
class _Block:
    """A cube standing on the floor; held_by names the car holding it, else None (free)."""

    ident: str
    label: str
    color: str
    rgb: Rgb
    size_m: float
    mass_kg: float
    pose: Pose2D
    held_by: Optional[str] = None

    @cached_property
    def shape(self) -> _Shape:
        return _Shape(polygon=rect_polygon(self.pose, self.size_m, self.size_m))


def _parse_wall(spec, rgb: Rgb) -> _Solid:
    _check_keys(spec, WALL_KEYS, (), "wall")
    ident = _ident(spec["id"], "wall")
    (x0, y0), (x1, y1) = _point(spec["from"], f"wall {ident!r} from"), _point(spec["to"], f"wall {ident!r} to")
    length = math.hypot(x1 - x0, y1 - y0)
    if not length > 0:
        raise ValueError(f"wall {ident!r} has zero length")
    center = Pose2D((x0 + x1) / 2, (y0 + y1) / 2, math.atan2(y1 - y0, x1 - x0))
    thickness = _positive(spec["thickness_m"], f"wall {ident!r} thickness_m")
    polygon = rect_polygon(center, length, thickness)
    return _Solid("wall", ident, _Shape(polygon=polygon), _positive(spec["height_m"], f"wall {ident!r} height_m"), rgb)


def _parse_obstacle(spec, default_rgb: Rgb) -> _Solid:
    """An obstacle from the arena-file dict shape; ValueError for a bad shape."""
    shape = spec.get("shape") if isinstance(spec, dict) else None
    if shape not in OBSTACLE_KEYS:
        raise ValueError(f"an obstacle must be a mapping with shape 'box' or 'cylinder', got {spec!r}")
    _check_keys(spec, OBSTACLE_KEYS[shape], ("rgb",), f"{shape} obstacle")
    ident = _ident(spec["id"], "obstacle")
    center = _point(spec["center"], f"obstacle {ident!r} center")
    height = _positive(spec["height_m"], f"obstacle {ident!r} height_m")
    rgb = _rgb(spec["rgb"], f"obstacle {ident!r} rgb") if "rgb" in spec else default_rgb
    if shape == "cylinder":
        footprint = _Shape(circle=(center, _positive(spec["radius_m"], f"obstacle {ident!r} radius_m")))
    else:
        length, width = _point(spec["size"], f"obstacle {ident!r} size")
        yaw = _number(spec["yaw"], f"obstacle {ident!r} yaw")
        if not (length > 0 and width > 0):
            raise ValueError(f"obstacle {ident!r} size must be > 0, got {spec['size']!r}")
        footprint = _Shape(polygon=rect_polygon(Pose2D(center[0], center[1], yaw), length, width))
    return _Solid("obstacle", ident, footprint, height, rgb)


def _parse_block(spec, colors: Dict[str, Rgb]) -> _Block:
    """A block from the arena-file dict shape; ValueError for a bad shape or an unknown colour."""
    _check_keys(spec, BLOCK_KEYS, (), "block")
    ident = _ident(spec["id"], "block")
    label, color = spec["label"], spec["color"]
    if not isinstance(label, str) or not label:
        raise ValueError(f"block {ident!r} label must be a non-empty string, got {label!r}")
    if not isinstance(color, str) or color not in colors:
        raise ValueError(f"block {ident!r} color must be one of {sorted(colors)}, got {color!r}")
    x, y = _point(spec["center"], f"block {ident!r} center")
    return _Block(
        ident=ident,
        label=label,
        color=color,
        rgb=colors[color],
        size_m=_positive(spec["size_m"], f"block {ident!r} size_m"),
        mass_kg=_positive(spec["mass_kg"], f"block {ident!r} mass_kg"),
        pose=Pose2D(x, y, wrap_angle(_number(spec["yaw"], f"block {ident!r} yaw"))),
    )


# ------------------------------------------------------------------------------------- config reading


def _fact_value(facts: dict, car_id: str, key: str):
    """The value of one fact of one car. Raises ConfigError naming car and key when it is missing or null."""
    where = f"car {car_id!r}: fact {key!r}"
    fact = facts.get(key)
    if fact is None:
        raise ConfigError(f"{where} is missing; add it to robots/{car_id}.yaml or its emulated overlay")
    if not isinstance(fact, dict) or "value" not in fact:
        raise ConfigError(f"{where} must be a mapping with a 'value', got {fact!r}")
    if fact["value"] is None or fact.get("evidence") == "unknown":
        raise ConfigError(
            f"{where} is unknown (value {fact['value']!r}, evidence {fact.get('evidence')!r}); unknown never "
            f"becomes a number: give it a value in robots/{car_id}.yaml or its emulated overlay"
        )
    return fact["value"]


@dataclass(frozen=True)
class _Facts:
    """Typed reads of one car's facts, all through _fact_value."""

    car_id: str
    facts: dict

    def _typed(self, key: str, check, kind: str):
        value = _fact_value(self.facts, self.car_id, key)
        if not check(value):
            raise ConfigError(f"car {self.car_id!r}: fact {key!r} must be {kind}, got {value!r}")
        return value

    def number(self, key: str) -> float:
        return float(self._typed(key, _is_number, "a finite number"))

    def positive(self, key: str) -> float:
        return float(self._typed(key, lambda v: _is_number(v) and v > 0, "a number > 0"))

    def integer(self, key: str) -> int:
        return self._typed(key, lambda v: isinstance(v, int) and not isinstance(v, bool), "an integer")

    def boolean(self, key: str) -> bool:
        return self._typed(key, lambda v: isinstance(v, bool), "true or false")

    def rgb(self, key: str) -> Rgb:
        value = _fact_value(self.facts, self.car_id, key)
        try:
            return _rgb(value, f"car {self.car_id!r}: fact {key!r}")
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    def has(self, feature: str) -> bool:
        fact = self.facts.get(f"{feature}.topic")
        return isinstance(fact, dict) and fact.get("value") is not None


@dataclass(frozen=True)
class _Gripper:
    starts_open: bool
    actuation_s: float
    jaw_x_min_m: float
    jaw_x_max_m: float
    jaw_half_width_m: float


@dataclass(frozen=True)
class _CarSpec:
    """What the config says about one car; constant for the life of the world."""

    ident: str
    left: MotorParams
    right: MotorParams
    track_m: float
    length_m: float
    width_m: float
    height_m: float
    rgb: Rgb
    start: Pose2D
    lidar_mount: Optional[Pose2D]
    camera_mount: Optional[Tuple[float, float, float]]  # mount_x_m, mount_z_m, pitch_down_rad
    gripper: Optional[_Gripper]


def _motor(read: _Facts, side: str) -> MotorParams:
    params = dict(
        pwm_start=read.integer("drive.pwm_start"),
        pwm_dead=read.integer("drive.pwm_dead"),
        pwm_max=read.integer("drive.pwm_max"),
        top_speed_mps=read.number("drive.top_speed_mps"),
        gain=read.number(f"drive.{side}_gain"),
        time_constant_s=read.number("drive.motor_time_constant_s"),
    )
    try:
        return MotorParams(**params)
    except ValueError as exc:
        raise ConfigError(f"car {read.car_id!r}: the drive.* facts give an unusable {side} motor: {exc}") from exc


def _gripper(read: _Facts) -> _Gripper:
    gripper = _Gripper(
        starts_open=read.boolean("gripper.starts_open"),
        actuation_s=read.number("gripper.actuation_s"),
        jaw_x_min_m=read.number("gripper.jaw_x_min_m"),
        jaw_x_max_m=read.number("gripper.jaw_x_max_m"),
        jaw_half_width_m=read.positive("gripper.jaw_half_width_m"),
    )
    if gripper.actuation_s < 0 or gripper.jaw_x_min_m > gripper.jaw_x_max_m:
        raise ConfigError(
            f"car {read.car_id!r}: need gripper.actuation_s >= 0 and gripper.jaw_x_min_m <= gripper.jaw_x_max_m, "
            f"got {gripper}"
        )
    return gripper


def _start_pose(start_poses: dict, car_id: str) -> Pose2D:
    pose = start_poses.get(car_id)
    if not isinstance(pose, dict):
        raise ConfigError(f"car {car_id!r}: arena.start_poses has no pose for it; add {car_id}: {{x, y, yaw}}")
    for key in ("x", "y", "yaw"):
        if not _is_number(pose.get(key)):
            raise ConfigError(f"car {car_id!r}: arena.start_poses.{car_id}.{key} must be a number, got {pose[key]!r}")
    return Pose2D(float(pose["x"]), float(pose["y"]), wrap_angle(float(pose["yaw"])))


def _parse_car(car, start_poses: dict) -> Tuple[_CarSpec, dict]:
    car_id = car.get("id") if isinstance(car, dict) else None
    if not isinstance(car_id, str) or not ID_RE.fullmatch(car_id):
        raise ConfigError(f"config cars: each car needs an id matching ^[a-z][a-z0-9_]*$, got {car!r:.80}")
    facts = car.get("facts")
    if not isinstance(facts, dict):
        raise ConfigError(f"car {car_id!r}: 'facts' must be a mapping, got {type(facts).__name__}")
    read = _Facts(car_id, facts)
    if not read.boolean("drive.holds_last_command"):
        raise ConfigError(
            f"car {car_id!r}: fact 'drive.holds_last_command' is false, but this emulator copies the ESP of "
            "motor_logic.ino, which holds the last command; fix the fact or the emulator"
        )
    lidar = camera = gripper = None
    if read.has("lidar"):
        mount = (read.number("lidar.mount_x_m"), read.number("lidar.mount_y_m"), read.number("lidar.mount_yaw_rad"))
        lidar = Pose2D(*mount)
    if read.has("camera"):
        pitch = math.radians(read.number("camera.pitch_down_deg"))
        camera = (read.number("camera.mount_x_m"), read.number("camera.mount_z_m"), pitch)
    if read.has("gripper"):
        gripper = _gripper(read)
    spec = _CarSpec(
        ident=car_id,
        left=_motor(read, "left"),
        right=_motor(read, "right"),
        track_m=read.positive("drive.wheel_base_m"),
        length_m=read.positive("body.length_m"),
        width_m=read.positive("body.width_m"),
        height_m=read.positive("body.height_m"),
        rgb=read.rgb("body.color_rgb"),
        start=_start_pose(start_poses, car_id),
        lidar_mount=lidar,
        camera_mount=camera,
        gripper=gripper,
    )
    return spec, facts


@dataclass(frozen=True)
class _Arena:
    boundary: Tuple[float, float, float, float]
    wall_height_m: float
    floor_rgb: Rgb
    background_rgb: Rgb
    wall_rgb: Rgb
    obstacle_rgb: Rgb
    colors: Dict[str, Rgb]
    walls: Tuple[_Solid, ...]
    obstacles: Tuple[_Solid, ...]
    blocks: Tuple[_Block, ...]
    texture: Optional[Tuple[float, float]] = None  # B3: (cell_m, shade), scene.py Scene.texture


def _texture(spec) -> Optional[Tuple[float, float]]:
    """B3: arena.surfaces.texture {cell_m, shade} -> (cell_m, shade); absent or null -> None (plain floor)."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) != {"cell_m", "shade"}:
        raise ValueError(f"arena.surfaces.texture must be a mapping with exactly cell_m and shade, got {spec!r}")
    cell = _positive(spec["cell_m"], "arena.surfaces.texture.cell_m")
    shade = _positive(spec["shade"], "arena.surfaces.texture.shade")
    if not shade < 1:
        raise ValueError(f"arena.surfaces.texture.shade must be < 1, got {shade!r}")
    return cell, shade


def _require(mapping, key: str, where: str):
    if not isinstance(mapping, dict) or mapping.get(key) is None:
        raise ConfigError(f"{where}: missing or null {key!r}")
    return mapping[key]


def _items(arena: dict, key: str, parse) -> tuple:
    items = arena.get(key)
    if not isinstance(items, list):
        raise ConfigError(f"arena.{key} must be a list, got {items!r}")
    parsed = []
    for index, spec in enumerate(items):
        try:
            parsed.append(parse(spec))
        except ValueError as exc:
            raise ConfigError(f"arena.{key}[{index}]: {exc}") from exc
    return tuple(parsed)


def _parse_arena(arena) -> _Arena:
    if not isinstance(arena, dict) or arena.get("schema") != ARENA_SCHEMA:
        raise ConfigError(f"config arena must be a {ARENA_SCHEMA!r} mapping")
    boundary = _require(arena, "boundary", "arena")
    surfaces = _require(arena, "surfaces", "arena")
    raw_colors = _require(arena, "colors", "arena")
    try:
        box = tuple(_number(boundary.get(k), f"arena.boundary.{k}") for k in ("x_min", "y_min", "x_max", "y_max"))
        wall_height = _positive(boundary.get("wall_height_m"), "arena.boundary.wall_height_m")
        rgbs = {k: _rgb(surfaces.get(k), f"arena.surfaces.{k}") for k in ("floor_rgb", "background_rgb", "wall_rgb",
                                                                           "obstacle_rgb")}
        colors = {name: _rgb(value, f"arena.colors.{name}") for name, value in raw_colors.items()}
        texture = _texture(surfaces.get("texture"))
    except (ValueError, AttributeError) as exc:
        raise ConfigError(f"arena: {exc}") from exc
    if not (box[2] > box[0] and box[3] > box[1]):
        raise ConfigError(f"arena.boundary needs x_max > x_min and y_max > y_min, got {box}")
    walls = _items(arena, "walls", lambda spec: _parse_wall(spec, rgbs["wall_rgb"]))
    obstacles = _items(arena, "obstacles", lambda spec: _parse_obstacle(spec, rgbs["obstacle_rgb"]))
    blocks = _items(arena, "blocks", lambda spec: _parse_block(spec, colors))
    return _Arena(box, wall_height, rgbs["floor_rgb"], rgbs["background_rgb"], rgbs["wall_rgb"], rgbs["obstacle_rgb"],
                  colors, walls, obstacles, blocks, texture)


def _boundary_prisms(arena: _Arena) -> Tuple[Prism, ...]:
    """The four boundary walls, BOUNDARY_WALL_THICKNESS_M thick, just outside the boundary."""
    x0, y0, x1, y1 = arena.boundary
    t = BOUNDARY_WALL_THICKNESS_M
    outlines = (
        ((x0 - t, y0 - t), (x1 + t, y0 - t), (x1 + t, y0), (x0 - t, y0)),
        ((x0 - t, y1), (x1 + t, y1), (x1 + t, y1 + t), (x0 - t, y1 + t)),
        ((x0 - t, y0), (x0, y0), (x0, y1), (x0 - t, y1)),
        ((x1, y0), (x1 + t, y0), (x1 + t, y1), (x1, y1)),
    )
    return tuple(
        Prism("wall", ident, outline, 0.0, arena.wall_height_m, arena.wall_rgb)
        for ident, outline in zip(BOUNDARY_WALL_IDS, outlines)
    )


# ------------------------------------------------------------------------------------- the world


@dataclass(frozen=True)
class _CarState:
    pose: Pose2D
    jaws_open: Optional[bool]
    command: SerialCommand = MOTORS_OFF
    v_left: float = 0.0
    v_right: float = 0.0
    blocked: bool = False
    pending: Optional[Tuple[bool, float]] = None  # (open, due time) of the gripper command in flight
    holding: Optional[str] = None
    hold_rel: Optional[Pose2D] = None  # pose of the held block in the car frame


def _locked(method):
    """Run a public World method under the world's re-entrant lock."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class World:
    """The cars, the arena and their emulated physics. All public methods are thread-safe."""

    def __init__(self, config: dict, seed: int = 0):
        """Build the world from an emulator config; ConfigError when a value it needs is missing or unusable.

        `seed` is kept as World.seed for the emulated sensors' random generators; the physics itself is
        deterministic and draws nothing from it.
        """
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {seed!r}")
        self._lock = threading.RLock()
        self._seed = seed
        config = copy.deepcopy(config)
        if not isinstance(config, dict) or config.get("schema") != CONFIG_SCHEMA:
            raise ConfigError(f"config must be a {CONFIG_SCHEMA!r} mapping")
        arena = _require(config, "arena", "config")
        cars = _require(config, "cars", "config")
        start_poses = _require(arena, "start_poses", "arena")
        if not isinstance(cars, list) or not cars:
            raise ConfigError("config: cars must be a non-empty list")
        self._specs: Dict[str, _CarSpec] = {}
        self._facts: Dict[str, dict] = {}
        for car in cars:
            spec, facts = _parse_car(car, start_poses)
            if spec.ident in self._specs:
                raise ConfigError(f"config cars: duplicate car id {spec.ident!r}")
            self._specs, self._facts = {**self._specs, spec.ident: spec}, {**self._facts, spec.ident: facts}
        self._arena = _parse_arena(arena)
        ids = (list(self._specs) + list(BOUNDARY_WALL_IDS)
               + [s.ident for s in self._arena.walls + self._arena.obstacles] + [b.ident for b in self._arena.blocks])
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ConfigError(f"ids must be unique across cars, walls, obstacles and blocks, repeated: {duplicates}")
        self._static_prisms = _boundary_prisms(self._arena) + tuple(w.scene_solid() for w in self._arena.walls)
        self._reset_state()
        self._check_start()

    # ----------------------------------------------------------------- state helpers (lock held)

    def _reset_state(self) -> None:
        self._t = 0.0
        self._obstacles = {o.ident: o for o in self._arena.obstacles}
        self._blocks = {b.ident: b for b in self._arena.blocks}
        self._cars = {
            car_id: _CarState(pose=spec.start, jaws_open=None if spec.gripper is None else spec.gripper.starts_open)
            for car_id, spec in self._specs.items()
        }

    def _check_start(self) -> None:
        for car_id in self._specs:
            for part in self._collider(car_id, self._cars[car_id].pose):
                hit = self._hit(part, skip_car=car_id)
                if hit:
                    raise ConfigError(f"car {car_id!r}: start pose footprint overlaps {hit}")
        for block in self._arena.blocks:
            hit = self._hit(block.shape, skip_blocks={block.ident})
            if hit:
                raise ConfigError(f"arena block {block.ident!r} overlaps {hit}")

    def _spec(self, car_id: str) -> _CarSpec:
        if car_id not in self._specs:
            raise KeyError(f"unknown car id {car_id!r} (known: {', '.join(self._specs)})")
        return self._specs[car_id]

    def _set_car(self, car_id: str, state: _CarState) -> None:
        self._cars = {**self._cars, car_id: state}

    def _set_block(self, block: _Block) -> None:
        self._blocks = {**self._blocks, block.ident: block}

    def _move_car(self, car_id: str, state: _CarState) -> None:
        """Set a car's state; a block it holds keeps its pose relative to the car."""
        self._set_car(car_id, state)
        if state.holding is not None:
            self._set_block(replace(self._blocks[state.holding], pose=compose(state.pose, state.hold_rel)))

    def _body(self, car_id: str, pose: Pose2D) -> _Shape:
        spec = self._specs[car_id]
        return _Shape(polygon=rect_polygon(pose, spec.length_m, spec.width_m))

    def _collider(self, car_id: str, pose: Pose2D) -> Tuple[_Shape, ...]:
        """The car's body at `pose`, plus the block it holds."""
        state = self._cars[car_id]
        if state.holding is None:
            return (self._body(car_id, pose),)
        size = self._blocks[state.holding].size_m
        return self._body(car_id, pose), _Shape(polygon=rect_polygon(compose(pose, state.hold_rel), size, size))

    def _hit(self, shape: _Shape, skip_car=None, skip_blocks=(), blocks=None, free_blocks=True) -> Optional[str]:
        """What `shape` overlaps: the outside of the boundary, a wall, an obstacle, a block or a car; else None."""
        if not _inside(shape, self._arena.boundary):
            return "the outside of the arena boundary"
        for solid in self._arena.walls + tuple(self._obstacles.values()):
            if _overlap(shape, solid.shape):
                return f"{solid.kind} {solid.ident!r}"
        for block in (self._blocks if blocks is None else blocks).values():
            if block.ident in skip_blocks or (block.held_by is None and not free_blocks):
                continue
            if _overlap(shape, block.shape):
                return f"block {block.ident!r}"
        for car_id, state in self._cars.items():
            if car_id != skip_car and _overlap(shape, self._body(car_id, state.pose)):
                return f"car {car_id!r}"
        return None

    def _check_new_id(self, ident: str) -> None:
        used = (set(self._specs) | set(BOUNDARY_WALL_IDS) | {w.ident for w in self._arena.walls}
                | set(self._obstacles) | set(self._blocks))
        if ident in used:
            raise ValueError(f"id {ident!r} is already used by a car, wall, obstacle or block")

    # ----------------------------------------------------------------- motion (lock held)

    def _targets(self, car_id: str) -> Tuple[float, float]:
        spec, command = self._specs[car_id], self._cars[car_id].command
        return (
            wheel_target_speed(command.left_pwm, command.left_dir, spec.left),
            wheel_target_speed(command.right_pwm, command.right_dir, spec.right),
        )

    def _reach(self, car_id: str) -> float:
        """Distance from the car origin to the farthest point of its collider."""
        spec, state = self._specs[car_id], self._cars[car_id]
        points = [(spec.length_m / 2, spec.width_m / 2)]
        if state.holding is not None:
            size = self._blocks[state.holding].size_m
            points += rect_polygon(state.hold_rel, size, size)
        return max(math.hypot(x, y) for x, y in points)

    def _substep_count(self, car_id: str, targets: Tuple[float, float], dt: float) -> int:
        """Sub-steps that keep every collider point within MAX_SUBSTEP_TRAVEL_M per sub-step.

        Both wheels share one time constant, so v and omega move monotonically from their current to their
        target values within the step: max(|now|, |target|) bounds them, and a point at distance r from the
        origin moves at most (v + omega * r) * dt.
        """
        state, spec = self._cars[car_id], self._specs[car_id]
        (left, right) = targets
        v = max(abs(state.v_left + state.v_right), abs(left + right)) / 2
        omega = max(abs(state.v_right - state.v_left), abs(right - left)) / spec.track_m
        return max(1, math.ceil((v + omega * self._reach(car_id)) * dt / MAX_SUBSTEP_TRAVEL_M))

    def _pushed_blocks(self, car_id: str, old: Pose2D, new: Pose2D, collider) -> Optional[Dict[str, _Block]]:
        """New poses of the free blocks the collider at `new` would overlap; None when one cannot move.

        A block moves by the car origin's displacement; if the car's rotation in the sub-step still leaves
        it overlapping, it is pushed out along the shortest separating axis (PUSH_MARGIN_M clear).
        """
        held = self._cars[car_id].holding
        moved = {}
        for block in self._blocks.values():
            if block.held_by is not None or not any(_overlap(block.shape, part) for part in collider):
                continue
            pose = Pose2D(block.pose.x + new.x - old.x, block.pose.y + new.y - old.y, block.pose.yaw)
            for part in collider:
                shift = separation_vector(rect_polygon(pose, block.size_m, block.size_m), part.polygon, PUSH_MARGIN_M)
                if shift is not None:
                    pose = Pose2D(pose.x + shift[0], pose.y + shift[1], pose.yaw)
            moved = {**moved, block.ident: replace(block, pose=pose)}
        blocks = {**self._blocks, **moved}
        for block in moved.values():
            if any(_overlap(block.shape, part) for part in collider):
                return None
            if self._hit(block.shape, skip_car=car_id, skip_blocks={block.ident, held}, blocks=blocks):
                return None
        return moved

    def _substep(self, car_id: str, targets: Tuple[float, float], dt: float) -> None:
        spec, state = self._specs[car_id], self._cars[car_id]
        left, right = targets
        tau_left, tau_right = spec.left.time_constant_s, spec.right.time_constant_s
        mean_left = lag_mean(state.v_left, left, dt, tau_left)
        mean_right = lag_mean(state.v_right, right, dt, tau_right)
        pose = integrate(state.pose, mean_left, mean_right, spec.track_m, dt)
        collider = self._collider(car_id, pose)
        held = {state.holding}
        hit = any(self._hit(part, skip_car=car_id, skip_blocks=held, free_blocks=False) for part in collider)
        pushed = None if hit else self._pushed_blocks(car_id, state.pose, pose, collider)
        if pushed is None:
            self._set_car(car_id, replace(state, v_left=0.0, v_right=0.0, blocked=True))
            return
        self._blocks = {**self._blocks, **pushed}
        speeds = dict(v_left=lag(state.v_left, left, dt, tau_left), v_right=lag(state.v_right, right, dt, tau_right))
        self._move_car(car_id, replace(state, pose=pose, **speeds))

    # ----------------------------------------------------------------- gripper (lock held)

    def _fire_gripper(self, car_id: str) -> None:
        """Apply the car's pending gripper command once it is due."""
        state = self._cars[car_id]
        if state.pending is None or state.pending[1] > self._t + TIME_TOLERANCE_S:
            return
        opening = state.pending[0]
        state = replace(state, pending=None, jaws_open=opening)
        if opening:
            if state.holding is not None:
                self._set_block(replace(self._blocks[state.holding], held_by=None))
            self._set_car(car_id, replace(state, holding=None, hold_rel=None))
            return
        gripper = self._specs[car_id].gripper
        center_x = (gripper.jaw_x_min_m + gripper.jaw_x_max_m) / 2
        candidates = []
        for block in self._blocks.values():
            rel = relative(state.pose, block.pose)
            in_jaws = gripper.jaw_x_min_m <= rel.x <= gripper.jaw_x_max_m and abs(rel.y) <= gripper.jaw_half_width_m
            if block.held_by is None and in_jaws:
                candidates.append((math.hypot(rel.x - center_x, rel.y), block, rel))
        if candidates:
            _, block, rel = min(candidates, key=lambda candidate: candidate[0])
            self._set_block(replace(block, held_by=car_id))
            state = replace(state, holding=block.ident, hold_rel=rel)
        self._set_car(car_id, state)

    def _release_block(self, car_id: str) -> None:
        state = self._cars[car_id]
        self._set_block(replace(self._blocks[state.holding], held_by=None))
        self._set_car(car_id, replace(state, holding=None, hold_rel=None))

    # ----------------------------------------------------------------- public API

    @property
    def car_ids(self) -> Tuple[str, ...]:
        return tuple(self._specs)

    @property
    def seed(self) -> int:
        return self._seed

    @_locked
    def fact(self, car_id: str, key: str):
        """The value of one fact; ConfigError naming car and key when it is missing or null."""
        self._spec(car_id)
        return copy.deepcopy(_fact_value(self._facts[car_id], car_id, key))

    @_locked
    def has(self, car_id: str, feature: str) -> bool:
        """Whether the car has the feature ("lidar", "camera", "depth", "gripper"): its `<feature>.topic` is not null."""
        if feature not in FEATURES:
            raise ValueError(f"feature must be one of {FEATURES}, got {feature!r}")
        return _Facts(car_id, self._facts[self._spec(car_id).ident]).has(feature)

    @_locked
    def apply_serial(self, car_id: str, line: str) -> str:
        """The ESP: a valid line replaces the held command ("OK"); anything else keeps it ("ERR")."""
        self._spec(car_id)
        command, reply = esp_apply(line)
        if command is not None:
            self._set_car(car_id, replace(self._cars[car_id], command=command))
        return reply

    @_locked
    def command_gripper(self, car_id: str, open_: bool) -> None:
        """Command the jaws; it takes effect gripper.actuation_s of simulated time later.

        A command for the state already targeted changes nothing (and does not restart the timer); a
        different one replaces the pending command.
        """
        spec = self._spec(car_id)
        if spec.gripper is None:
            raise ValueError(f"car {car_id!r} has no gripper (its gripper.topic is null or absent)")
        if not isinstance(open_, bool):
            raise TypeError(f"open_ must be a bool, got {open_!r}")
        state = self._cars[car_id]
        target = state.jaws_open if state.pending is None else state.pending[0]
        if open_ == target:
            return
        pending = None if open_ == state.jaws_open else (open_, self._t + spec.gripper.actuation_s)
        self._set_car(car_id, replace(state, pending=pending))
        self._fire_gripper(car_id)

    @_locked
    def step(self, dt: float) -> None:
        """Advance simulated time by dt seconds (> 0): motors, motion with collisions, then gripper events."""
        if not _is_number(dt) or dt <= 0:
            raise ValueError(f"step needs a finite dt > 0 in seconds, got {dt!r}")
        self._cars = {car_id: replace(state, blocked=False) for car_id, state in self._cars.items()}
        targets = {car_id: self._targets(car_id) for car_id in self._specs}
        moving = [
            car_id for car_id, state in self._cars.items()
            if any(v != 0.0 for v in (state.v_left, state.v_right, *targets[car_id]))
        ]
        count = max([1] + [self._substep_count(car_id, targets[car_id], dt) for car_id in moving])
        for _ in range(count):
            for car_id in moving:
                if not self._cars[car_id].blocked:
                    self._substep(car_id, targets[car_id], dt / count)
        self._t += dt
        for car_id in self._specs:
            self._fire_gripper(car_id)

    @_locked
    def scene(self) -> Scene:
        """An independent snapshot of every solid a sensor can see."""
        obstacles = tuple(o.scene_solid() for o in self._obstacles.values())
        blocks = tuple(Prism("block", b.ident, b.shape.polygon, 0.0, b.size_m, b.rgb) for b in self._blocks.values())
        cars = tuple(
            Prism("car", car_id, self._body(car_id, state.pose).polygon, 0.0, spec.height_m, spec.rgb)
            for (car_id, state), spec in zip(self._cars.items(), self._specs.values())
        )
        return Scene(
            boundary=self._arena.boundary,
            prisms=self._static_prisms + tuple(o for o in obstacles if isinstance(o, Prism)) + blocks + cars,
            cylinders=tuple(o for o in obstacles if isinstance(o, Cylinder)),
            floor_rgb=self._arena.floor_rgb,
            background_rgb=self._arena.background_rgb,
            texture=self._arena.texture,
        )

    @_locked
    def car_pose(self, car_id: str) -> Pose2D:
        self._spec(car_id)
        return self._cars[car_id].pose

    @_locked
    def lidar_pose(self, car_id: str) -> Pose2D:
        """Pose of frame `laser`: the car pose composed with the lidar mount."""
        spec = self._spec(car_id)
        if spec.lidar_mount is None:
            raise ValueError(f"car {car_id!r} has no lidar (its lidar.topic is null or absent)")
        return compose(self._cars[car_id].pose, spec.lidar_mount)

    @_locked
    def camera_pose(self, car_id: str) -> Tuple[float, float, float, float, float]:
        """(x, y, z, yaw, pitch_down_rad) of the camera's optical centre."""
        spec = self._spec(car_id)
        if spec.camera_mount is None:
            raise ValueError(f"car {car_id!r} has no camera (its camera.topic is null or absent)")
        pose = self._cars[car_id].pose
        mount_x, mount_z, pitch = spec.camera_mount
        return (pose.x + mount_x * math.cos(pose.yaw), pose.y + mount_x * math.sin(pose.yaw), mount_z, pose.yaw, pitch)

    @_locked
    def truth(self) -> dict:
        """JSON-able emulator truth (schema hive.emulator-truth.v1).

        Emulator truth is for test scripts only, never for agents: an agent sees the world only through the
        emulated sensors.
        """
        cars = {}
        for car_id, state in self._cars.items():
            gripper = None
            if self._specs[car_id].gripper is not None:
                target = state.jaws_open if state.pending is None else state.pending[0]
                gripper = {"open": state.jaws_open, "target_open": target, "holding": state.holding}
            c = state.command
            cars[car_id] = {
                "x": state.pose.x, "y": state.pose.y, "yaw": state.pose.yaw,
                "v_left": state.v_left, "v_right": state.v_right, "blocked": state.blocked,
                "wheel_cmd": {"left_pwm": c.left_pwm, "left_dir": c.left_dir, "right_pwm": c.right_pwm,
                              "right_dir": c.right_dir},
                "gripper": gripper,
            }
        blocks = {
            b.ident: {"x": b.pose.x, "y": b.pose.y, "yaw": b.pose.yaw, "held_by": b.held_by, "label": b.label,
                      "color": b.color}
            for b in self._blocks.values()
        }
        obstacles = list(self._obstacles)
        return {"schema": TRUTH_SCHEMA, "t": self._t, "cars": cars, "blocks": blocks, "obstacles": obstacles}

    @_locked
    def reset(self) -> None:
        """Arena obstacles and blocks, start poses, motors off, jaws at starts_open, nothing held, time 0."""
        self._reset_state()

    @_locked
    def add_obstacle(self, spec: dict) -> None:
        """Add an obstacle (arena-file dict shape); ValueError for a duplicate id, a bad shape or an overlap."""
        obstacle = _parse_obstacle(spec, self._arena.obstacle_rgb)
        self._check_new_id(obstacle.ident)
        hit = self._hit(obstacle.shape)
        if hit:
            raise ValueError(f"add_obstacle refused: obstacle {obstacle.ident!r} would overlap {hit}")
        self._obstacles = {**self._obstacles, obstacle.ident: obstacle}

    @_locked
    def remove_obstacle(self, obstacle_id: str) -> None:
        if obstacle_id not in self._obstacles:
            raise KeyError(f"unknown obstacle id {obstacle_id!r} (known: {', '.join(self._obstacles)})")
        self._obstacles = {k: v for k, v in self._obstacles.items() if k != obstacle_id}

    @_locked
    def place_block(self, spec: dict) -> None:
        """Add a block (arena-file dict shape); ValueError for a duplicate id, a bad shape or an overlap."""
        block = _parse_block(spec, self._arena.colors)
        self._check_new_id(block.ident)
        hit = self._hit(block.shape)
        if hit:
            raise ValueError(f"place_block refused: block {block.ident!r} would overlap {hit}")
        self._set_block(block)

    @_locked
    def remove_block(self, block_id: str) -> None:
        """Remove a block; a held block is released first."""
        if block_id not in self._blocks:
            raise KeyError(f"unknown block id {block_id!r} (known: {', '.join(self._blocks)})")
        if self._blocks[block_id].held_by is not None:
            self._release_block(self._blocks[block_id].held_by)
        self._blocks = {k: v for k, v in self._blocks.items() if k != block_id}

    @_locked
    def set_pose(self, car_id: str, x: float, y: float, yaw: float) -> None:
        """Teleport a car (and the block it holds); zeroes its wheel speeds, keeps its held command."""
        self._spec(car_id)
        pose = Pose2D(_number(x, "x"), _number(y, "y"), wrap_angle(_number(yaw, "yaw")))
        state = self._cars[car_id]
        for part in self._collider(car_id, pose):
            hit = self._hit(part, skip_car=car_id, skip_blocks={state.holding})
            if hit:
                raise ValueError(f"set_pose refused: car {car_id!r} at ({x}, {y}, {yaw}) overlaps {hit}")
        self._move_car(car_id, replace(state, pose=pose, v_left=0.0, v_right=0.0, blocked=False))


def main(argv=None) -> int:
    """`python -m hive_car_emulator.world --config FILE`: the emulator process. ROS is imported only here."""
    from hive_car_emulator.emulator import run

    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
