"""Emulated pinhole camera (numpy; cv2 only to fill polygons; no ROS): a Scene and a camera pose in, an rgb8 frame out.

Everything here is emulated, and the frame is not meant to look real: it exists to exercise an HSV +
region-of-interest pipeline. It shows a plain sky, a floor with a 0.5 m grid of darker lines (so the image
changes when the car moves) and flat-coloured solids whose side faces are shaded by a fixed horizontal light.

- B3: with the scene's texture (cell_m, shade) every cell of the floor, the walls and the obstacles (not blocks,
  not cars) has its brightness scaled by a fixed pseudo-random factor in [1 - shade, 1 + shade] (seeded, anchored to
  the arena: floor cells by (x, y), solid cells by (x, y, z) from the depth buffer), so a visual odometry finds
  corners as on real surfaces; hue and saturation stay the surface's.
- Pinhole: principal point ((width - 1) / 2, (height - 1) / 2), square pixels, no distortion. Camera axes:
  x right, y down, z along the optical axis, which is the heading `yaw` tilted down by `pitch_down_rad`.
- Every pixel looks along the ray through its centre. A ray that reaches the floor plane z = 0 sees the floor,
  any other ray (at or above the horizon) the sky.
- Solids: the vertical side quads and the top face of every Prism, every Cylinder as a 16-sided prism. Faces
  turned away are culled; the others are clipped against the near plane (0.02 m), filled with cv2 and kept per
  pixel only where their inverse depth beats the depth buffer, which starts at the floor's (0 for the sky).
- Prism polygons must be convex and counter-clockwise (the scene.py contract); render refuses others.

The caller removes the camera's own car from the Scene first (Scene.without).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

import cv2
import numpy as np

from hive_car_emulator.scene import Prism, Scene

ENCODING = "rgb8"
NEAR_M = 0.02
GRID_M = 0.5
GRID_LINE_HALF_WIDTH_M = 0.0075
GRID_LINE_SHADE = 0.75
LIGHT = np.array([0.6, 0.8])  # fixed horizontal light direction, unit length
AMBIENT, DIFFUSE = 0.55, 0.45
CYLINDER_SIDES = 16
_SUBPIXEL_BITS = 8  # fractional bits of the vertex coordinates handed to cv2.fillConvexPoly
TEXTURE_CELLS = 1024  # B3: the texture repeats every 1024 cells (51.2 m at 5 cm cells)
TEXTURE_FINE = 4  # B3: the fine octave's cells are a quarter of cell_m
TEXTURE_SHIFT = 0.37  # B3: the solids' lattice offset, in fine cells (see _texture_solids)
TEXTURED_KINDS = ("wall", "obstacle")  # B3: the arena's own solids; blocks and cars stay flat-coloured
TEXTURE_SEED = 20261203
_TEXTURE = np.random.default_rng(TEXTURE_SEED).uniform(-1.0, 1.0, (TEXTURE_CELLS, TEXTURE_CELLS))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check(ok: bool, problem: str) -> None:
    if not ok:
        raise ValueError(problem)


def _required(values: Mapping[str, Any], key: str) -> Any:
    value = values.get(key)
    _check(value is not None, f"{key} is missing or null; the emulated camera needs it (unknown never defaults)")
    return value


@dataclass(frozen=True)
class CameraParams:
    """Camera parameters, each named like its fact `camera.<field>` (COMMON contract 2). Validated on creation."""

    width: int
    height: int
    hfov_deg: float
    noise_sigma: float
    encoding: str

    def __post_init__(self):
        for name in ("width", "height"):
            value = getattr(self, name)
            _check(isinstance(value, int) and not isinstance(value, bool) and value > 0,
                   f"camera.{name} must be a positive integer, got {value!r}")
        _check(_is_number(self.hfov_deg) and 0 < self.hfov_deg < 180,
               f"camera.hfov_deg must be a number of degrees strictly between 0 and 180, got {self.hfov_deg!r}")
        _check(_is_number(self.noise_sigma) and self.noise_sigma >= 0,
               f"camera.noise_sigma must be a finite number >= 0, got {self.noise_sigma!r}")
        _check(self.encoding == ENCODING,
               f"camera.encoding must be {ENCODING!r}: the emulator renders RGB frames, got {self.encoding!r}")

    @classmethod
    def from_facts(cls, values: Mapping[str, Any]) -> "CameraParams":
        """Parameters from a mapping "camera.<field>" -> value; other keys are ignored."""
        return cls(**{f.name: _required(values, f"camera.{f.name}") for f in fields(cls)})

    @property
    def focal_px(self) -> float:
        """Focal length in pixels, fx == fy: (width / 2) / tan(hfov / 2)."""
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)


@dataclass(frozen=True)
class CameraPose:
    """The optical centre in the arena frame (z above the floor), its heading `yaw` and its tilt below the horizon."""

    x: float
    y: float
    z: float
    yaw: float
    pitch_down_rad: float

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            _check(_is_number(value), f"CameraPose.{f.name} must be a finite number, got {value!r}")
        _check(self.z > 0, f"CameraPose.z must be above the floor (> 0 m), got {self.z}")


@dataclass(frozen=True)
class _View:
    """One frame's camera: centre and axes in the arena frame (rows: x right, y down, z forward), intrinsics."""

    centre: np.ndarray
    axes: np.ndarray
    focal: float
    cx: float
    cy: float
    width: int
    height: int


def render(scene: Scene, pose: CameraPose, params: CameraParams, rng: np.random.Generator) -> np.ndarray:
    """One emulated frame: shape (height, width, 3), uint8, RGB order (encoding rgb8)."""
    return render_with_depth(scene, pose, params, rng)[0]


def render_with_depth(scene: Scene, pose: CameraPose, params: CameraParams,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """One emulated frame and its depth (B2): the depth buffer as float32 metres along the optical axis (z, as a
    RealSense reports it), 0 for the sky (no return). The depth is noise-free and registered to the frame by
    construction (the same pinhole)."""
    view = _view(pose, params)
    image, inv_depth = _floor_and_sky(scene, view)
    textured = np.zeros(inv_depth.shape, dtype=bool) if scene.texture is not None else None
    for polygon, z0, z1, rgb, kind in _solids(scene):
        _draw_solid(view, polygon, z0, z1, rgb, image, inv_depth, textured, kind in TEXTURED_KINDS)
    with np.errstate(divide="ignore"):
        depth = np.where(inv_depth > 0, 1.0 / inv_depth, 0.0).astype(np.float32)
    if textured is not None and textured.any():
        _texture_solids(view, image, depth, textured, *scene.texture)
    return _with_noise(image, params.noise_sigma, rng), depth


def _texture_solids(view: _View, image: np.ndarray, depth: np.ndarray, textured: np.ndarray, cell_m: float,
                    shade: float) -> None:
    """B3: scale the textured solids' pixels by the texture factor of the arena point each one sees (from depth)."""
    v, u = np.nonzero(textured)
    z = depth[v, u].astype(float)
    a, b = (u - view.cx) / view.focal, (v - view.cy) / view.focal
    right, down, forward = view.axes
    pts = view.centre + z[:, None] * (a[:, None] * right + b[:, None] * down + forward)
    # the lattice is shifted off round coordinates: a wall face at x = 4.0 m lies on a cell boundary, where the
    # depth's float error flipped the cell from pixel to pixel (a moire that changed every frame; VO lost it up close)
    shift = TEXTURE_SHIFT * cell_m / TEXTURE_FINE
    iz = np.floor(pts[:, 2] / cell_m + TEXTURE_SHIFT).astype(np.int64)
    factor = _texture_factor(pts[:, 0] + shift + iz * 7 * cell_m, pts[:, 1] + shift + iz * 13 * cell_m, cell_m, shade)
    image[v, u] = np.clip(np.rint(image[v, u] * factor[:, None]), 0, 255).astype(np.uint8)


def depth_mm(depth_m: np.ndarray) -> np.ndarray:
    """16UC1 millimetres of a float metre depth (the RealSense encoding): rounded, 0 kept for no return and for
    anything beyond the 16-bit range (65.535 m)."""
    mm = np.rint(depth_m * 1000.0)
    return np.where((mm > 0) & (mm <= 65535), mm, 0).astype(np.uint16)


def black_frame(params: CameraParams) -> np.ndarray:
    """An all-zero frame of the camera's shape and dtype."""
    return np.zeros((params.height, params.width, 3), dtype=np.uint8)


def _view(pose: CameraPose, params: CameraParams) -> _View:
    cos_yaw, sin_yaw = math.cos(pose.yaw), math.sin(pose.yaw)
    cos_pitch, sin_pitch = math.cos(pose.pitch_down_rad), math.sin(pose.pitch_down_rad)
    forward = (cos_yaw * cos_pitch, sin_yaw * cos_pitch, -sin_pitch)
    right = (sin_yaw, -cos_yaw, 0.0)
    down = (-sin_pitch * cos_yaw, -sin_pitch * sin_yaw, -cos_pitch)  # forward x right
    return _View(np.array([pose.x, pose.y, pose.z]), np.array([right, down, forward]), params.focal_px,
                 (params.width - 1) / 2, (params.height - 1) / 2, params.width, params.height)


def _floor_and_sky(scene: Scene, view: _View) -> tuple[np.ndarray, np.ndarray]:
    """The background frame and its inverse-depth buffer: floor with grid lines below the horizon, sky above."""
    right, down, forward = view.axes
    col = (np.arange(view.width) - view.cx) / view.focal  # camera x / z of each column's rays
    row = (np.arange(view.height) - view.cy) / view.focal  # camera y / z of each row's rays
    ray_z = forward[2] + row * down[2]  # arena z per unit depth of each row's rays (the camera x axis is level)
    floor = ray_z < 0
    inv_depth = np.repeat(np.where(floor, -ray_z / view.centre[2], 0.0)[:, None], view.width, axis=1)
    image = np.empty((view.height, view.width, 3), dtype=np.uint8)
    image[~floor] = scene.background_rgb
    depth = (view.centre[2] / -ray_z[floor])[:, None]
    lead = forward[:2] + row[floor, None] * down[:2]  # arena x, y per unit depth, before the column term
    ground_x = view.centre[0] + depth * (lead[:, 0:1] + col * right[0])
    ground_y = view.centre[1] + depth * (lead[:, 1:2] + col * right[1])
    on_line = _on_grid_line(ground_x) | _on_grid_line(ground_y)
    floor_rgb = np.array(scene.floor_rgb, dtype=float)
    if scene.texture is None:
        shades = np.array([floor_rgb, np.rint(floor_rgb * GRID_LINE_SHADE)], dtype=np.uint8)
        image[floor] = shades[on_line.astype(np.intp)]
        return image, inv_depth
    factor = _texture_factor(ground_x, ground_y, *scene.texture) * np.where(on_line, GRID_LINE_SHADE, 1.0)
    image[floor] = np.clip(np.rint(factor[..., None] * floor_rgb), 0, 255).astype(np.uint8)
    return image, inv_depth


def _texture_factor(x: np.ndarray, y: np.ndarray, cell_m: float, shade: float) -> np.ndarray:
    """B3: the texture's brightness factor at arena points (x, y), in [1 - shade, 1 + shade]: two octaves anchored to
    the arena frame, cells of cell_m (weight 0.6) and of cell_m / TEXTURE_FINE (0.4), so a camera finds corners both
    far away and up close (one octave of 5 cm cells left too few at 0.3 m from a wall)."""
    def octave(cell, offset):
        ix = (np.floor(x / cell).astype(np.int64) + offset) % TEXTURE_CELLS
        iy = (np.floor(y / cell).astype(np.int64) + offset) % TEXTURE_CELLS
        return _TEXTURE[ix, iy]
    return 1.0 + shade * (0.6 * octave(cell_m, 0) + 0.4 * octave(cell_m / TEXTURE_FINE, TEXTURE_CELLS // 2))


def _on_grid_line(coord: np.ndarray) -> np.ndarray:
    cells = coord / GRID_M
    return np.abs(cells - np.rint(cells)) * GRID_M < GRID_LINE_HALF_WIDTH_M


def _solids(scene: Scene):
    """(counter-clockwise footprint (k, 2), z0, z1, rgb, kind) of every solid; cylinders become 16-gons."""
    for prism in scene.prisms:
        yield _checked_polygon(prism), prism.z0, prism.z1, prism.rgb, prism.kind
    angles = np.arange(CYLINDER_SIDES) * (2 * math.pi / CYLINDER_SIDES)
    ring = np.column_stack([np.cos(angles), np.sin(angles)])
    for cylinder in scene.cylinders:
        yield (np.asarray(cylinder.center, dtype=float) + cylinder.radius * ring, cylinder.z0, cylinder.z1,
               cylinder.rgb, cylinder.kind)


def _checked_polygon(prism: Prism) -> np.ndarray:
    """The footprint as an array; refused unless convex and counter-clockwise (every vertex left of every edge)."""
    polygon = np.asarray(prism.polygon, dtype=float)
    edges = np.roll(polygon, -1, axis=0) - polygon
    rel = polygon[None, :, :] - polygon[:, None, :]  # rel[i, j] = vertex j - vertex i
    side = edges[:, None, 0] * rel[:, :, 1] - edges[:, None, 1] * rel[:, :, 0]
    scale = np.hypot(edges[:, None, 0], edges[:, None, 1]) * np.hypot(rel[:, :, 0], rel[:, :, 1])
    area2 = np.sum(polygon[:, 0] * np.roll(polygon[:, 1], -1) - np.roll(polygon[:, 0], -1) * polygon[:, 1])
    _check(area2 > 0 and bool(np.all(side >= -1e-9 * scale)),
           f"Prism {prism.ident!r}: the polygon must be convex and counter-clockwise (scene.py), got {prism.polygon}")
    return polygon


def _draw_solid(view: _View, polygon: np.ndarray, z0: float, z1: float, rgb, image: np.ndarray,
                inv_depth: np.ndarray, textured: np.ndarray | None = None, is_textured: bool = False) -> None:
    """Draw the side faces turned to the camera and, seen from above, the top face of one solid."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):  # a repeated vertex gives a zero-length edge, never drawn
        normals = np.column_stack([edges[:, 1], -edges[:, 0]]) / lengths[:, None]  # outward: counter-clockwise
    facing = (lengths > 0) & (np.einsum("ij,ij->i", normals, view.centre[:2] - polygon) > 0)
    colour = np.asarray(rgb, dtype=float)
    shaded = np.rint(colour * (AMBIENT + DIFFUSE * np.abs(normals @ LIGHT))[:, None]).astype(np.uint8)
    bottom, top = _to_camera(view, polygon, z0), _to_camera(view, polygon, z1)
    count = len(polygon)
    for i in np.flatnonzero(facing):
        j = (i + 1) % count
        normal = view.axes @ np.array([normals[i, 0], normals[i, 1], 0.0])
        _fill(view, np.array([bottom[i], bottom[j], top[j], top[i]]), normal, shaded[i], image, inv_depth, textured,
              is_textured)
    if view.centre[2] > z1:
        _fill(view, top, view.axes[:, 2], colour.astype(np.uint8), image, inv_depth, textured, is_textured)


def _to_camera(view: _View, polygon: np.ndarray, z: float) -> np.ndarray:
    points = np.column_stack([polygon, np.full(len(polygon), z)])
    return (points - view.centre) @ view.axes.T


def _fill(view: _View, face: np.ndarray, normal: np.ndarray, colour: np.ndarray, image: np.ndarray,
          inv_depth: np.ndarray, textured: np.ndarray | None = None, is_textured: bool = False) -> None:
    """Draw one planar convex face (camera coordinates, `normal` outward) where it is nearer than the buffer."""
    face = _clip(face, 2, NEAR_M, keep_above=True)
    if len(face) < 3:
        return
    offset = normal @ face[0]  # face plane: normal . p = offset, negative for a face turned to the camera
    inv_z = 1.0 / face[:, 2]
    uv = np.column_stack([view.cx + view.focal * face[:, 0] * inv_z, view.cy + view.focal * face[:, 1] * inv_z])
    for axis, size in ((0, view.width), (1, view.height)):  # keep cv2's integer coordinates small
        uv = _clip(_clip(uv, axis, -1.0, keep_above=True), axis, float(size), keep_above=False)
    if len(uv) < 3:
        return
    u0, v0 = np.maximum(np.floor(uv.min(axis=0)).astype(int), 0)
    u1, v1 = np.minimum(np.ceil(uv.max(axis=0)).astype(int), (view.width - 1, view.height - 1))
    if u0 > u1 or v0 > v1:
        return
    mask = np.zeros((v1 - v0 + 1, u1 - u0 + 1), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint((uv - (u0, v0)) * (1 << _SUBPIXEL_BITS)).astype(np.int32), 1, cv2.LINE_8,
                       _SUBPIXEL_BITS)
    # Over a plane 1/z is affine in the pixel: 1/z = normal . (a, b, 1) / offset,
    # with a = (u - cx) / f and b = (v - cy) / f.
    col = (np.arange(u0, u1 + 1) - view.cx) / view.focal
    row = (np.arange(v0, v1 + 1) - view.cy) / view.focal
    w = ((normal[2] + normal[1] * row) / offset)[:, None] + (normal[0] / offset) * col
    w = np.clip(w, inv_z.min(), inv_z.max())  # pixels cv2 fills along the edges may lie just off the face
    depth = inv_depth[v0:v1 + 1, u0:u1 + 1]
    nearer = mask.astype(bool) & (w > depth)
    np.copyto(depth, w, where=nearer)
    np.copyto(image[v0:v1 + 1, u0:u1 + 1], colour, where=nearer[..., None])
    if textured is not None:
        textured[v0:v1 + 1, u0:u1 + 1][nearer] = is_textured


def _clip(polygon: np.ndarray, axis: int, bound: float, keep_above: bool) -> np.ndarray:
    """Sutherland-Hodgman: the part of convex `polygon` (one point per row) on one side of coordinate == bound."""
    side = polygon[:, axis] - bound if keep_above else bound - polygon[:, axis]
    inside = side >= 0
    if inside.all():
        return polygon
    if not inside.any():
        return polygon[:0]
    out = []
    for i in range(len(polygon)):
        j = (i + 1) % len(polygon)
        if inside[i]:
            out.append(polygon[i])
        if inside[i] != inside[j]:
            out.append(polygon[i] + (polygon[j] - polygon[i]) * (side[i] / (side[i] - side[j])))
    return np.array(out)


def _with_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """N(0, sigma) per channel, rounded and clipped to 0..255; sigma 0 returns the frame untouched."""
    if sigma == 0:
        return image
    noisy = image + sigma * rng.standard_normal(image.shape, dtype=np.float32)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
