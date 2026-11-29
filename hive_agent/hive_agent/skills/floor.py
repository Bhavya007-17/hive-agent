"""The floor homography of a fixed camera (A11): the image pixel of a floor contact point -> arena x, y (metres).

`hive-agent teach floor` fits it from at least perception.floor.min_marks marks (a pixel and its typed arena
coordinates) with the normalized DLT (Hartley): both point sets are moved to their centroid and scaled to a mean
distance of sqrt(2), the 2n x 9 system is solved by SVD and the result is denormalized. The fit's quality is the
RMS, in pixels, of each typed coordinate taken back into the image through H^-1 against the pixel measured for it:
4 marks fit any homography exactly (RMS 0 checks nothing), so a teach needs more, and a wrong coordinate shows as
a large RMS.

A fit is refused for fewer than 4 marks, mismatched pairs, a non-finite value, a mark given twice, collinear
marks (in the image or on the floor) and marks on both sides of the fitted horizon (a point whose projective
scale w changes sign went through infinity: no camera sees that floor).

sigma_m(h, px, rms) is the position sigma of one floor point: the local metres per pixel at px (the larger
singular value of the map's Jacobian) times sqrt(rms^2 + 1): the fit's own residual plus one pixel of contact
point (the blob's lowest row is an integer). Pure numpy: no ROS, no camera, no arena."""
import math
from dataclasses import dataclass

import numpy as np

MIN_POINTS = 4
_W_EPS = 1e-9          # |w| below this: on the horizon
_COLLINEAR = 1e-4      # smallest / largest principal variance of a point set below this: collinear
_RANK = 1e-9           # second-smallest / largest singular value of the DLT system below this: no unique H
_SAME_POINT_PX, _SAME_POINT_M = 0.5, 1e-3


class FloorError(ValueError):
    """A mark set no floor homography can be fitted to."""


@dataclass(frozen=True)
class Fit:
    h: tuple            # 3x3 rows, image px -> arena m, unit Frobenius norm, w > 0 at every mark
    rms_px: float
    residuals_px: tuple  # per mark: |H^-1(typed xy) - measured px|


def _points(values, what):
    try:
        pts = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        raise FloorError(f"{what} must be [x, y] pairs") from None
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise FloorError(f"{what} must be [x, y] pairs, got shape {pts.shape}")
    if not np.isfinite(pts).all():
        raise FloorError(f"{what} must be finite numbers")
    return pts


def _normalizer(pts):
    centre = pts.mean(axis=0)
    spread = np.mean(np.linalg.norm(pts - centre, axis=1))
    s = math.sqrt(2.0) / spread
    return np.array([[s, 0.0, -s * centre[0]], [0.0, s, -s * centre[1]], [0.0, 0.0, 1.0]])


def _collinear(pts):
    var = np.linalg.eigvalsh(np.cov((pts - pts.mean(axis=0)).T))
    return not var[-1] > 0 or var[0] / var[-1] < _COLLINEAR


def _repeated(pts, tol):
    return any(np.linalg.norm(pts[i] - pts[j]) < tol for i in range(len(pts)) for j in range(i + 1, len(pts)))


def _homogeneous(pts):
    return np.c_[pts, np.ones(len(pts))]


def _matrix(h):
    m = np.asarray(h, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise FloorError(f"a homography is 3x3 finite numbers, got shape {m.shape}")
    return m


def as_rows(h):
    """H as a 3x3 list of floats (how the teach entry stores it)."""
    return [[float(v) for v in row] for row in _matrix(h)]


def _apply(m, point):
    x, y, w = m @ np.array([float(point[0]), float(point[1]), 1.0])
    if not w > _W_EPS:
        return None
    return float(x / w), float(y / w)


def to_floor(h, px):
    """Arena (x, y) in metres of image pixel px, None when px is at or beyond the horizon."""
    return _apply(_matrix(h), px)


def to_image(h, xy):
    """Image (u, v) of arena point xy, None when it is not in front of the camera."""
    m = _matrix(h)
    inv = np.linalg.inv(m)
    x, y, w = inv @ np.array([float(xy[0]), float(xy[1]), 1.0])
    if w == 0:
        return None
    u, v = x / w, y / w
    # in front of the camera: the pixel maps back with w > 0 (the sign of the forward map's scale)
    return (float(u), float(v)) if _apply(m, (u, v)) is not None else None


def reprojection(h, px, xy):
    """(rms in px, per-mark residuals in px) of the typed points xy taken into the image against the pixels px.
    A typed point that is not in front of the camera has an infinite residual."""
    px, xy = _points(px, "pixels"), _points(xy, "arena points")
    residuals = []
    for p, q in zip(px, xy):
        back = to_image(h, q)
        residuals.append(math.inf if back is None else float(math.hypot(back[0] - p[0], back[1] - p[1])))
    rms = math.sqrt(sum(r * r for r in residuals) / len(residuals)) if residuals else math.inf
    return rms, tuple(residuals)


def fit(px, xy):
    """The Fit of marks: px (measured image pixels) paired in order with xy (typed arena metres). FloorError when
    the set is too small, malformed, repeated, collinear or straddles the fitted horizon."""
    px, xy = _points(px, "pixels"), _points(xy, "arena points")
    if len(px) != len(xy):
        raise FloorError(f"{len(px)} pixels but {len(xy)} arena points: marks are pairs")
    if len(px) < MIN_POINTS:
        raise FloorError(f"a floor homography needs at least {MIN_POINTS} marks, got {len(px)}")
    if _repeated(px, _SAME_POINT_PX) or _repeated(xy, _SAME_POINT_M):
        raise FloorError("a mark is given twice (two marks at the same pixel or the same arena point)")
    if _collinear(px) or _collinear(xy):
        raise FloorError("the marks are collinear: spread them over the floor the camera sees")
    tp, tq = _normalizer(px), _normalizer(xy)
    p, q = (tp @ _homogeneous(px).T).T, (tq @ _homogeneous(xy).T).T
    rows = []
    for (u, v, _), (x, y, _) in zip(p, q):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])
    _, s, vt = np.linalg.svd(np.asarray(rows))
    if s[-2] / s[0] < _RANK:
        raise FloorError("the marks do not determine a homography (degenerate configuration)")
    m = np.linalg.inv(tq) @ vt[-1].reshape(3, 3) @ tp
    w = (m @ _homogeneous(px).T)[2]
    if np.all(w < 0):
        m, w = -m, -w
    m = m / np.linalg.norm(m)  # scale only: the sign that gives w > 0 at the marks is kept
    w = (m @ _homogeneous(px).T)[2]
    if not np.all(w > _W_EPS):
        raise FloorError("the marks lie on both sides of the fitted horizon: a typed coordinate is wrong")
    rms, residuals = reprojection(m, px, xy)
    return Fit(h=tuple(tuple(float(v) for v in row) for row in m), rms_px=rms, residuals_px=residuals)


def sigma_m(h, px, rms_px):
    """Position sigma (m) of the floor point at px: local metres per pixel x sqrt(rms_px^2 + 1); None beyond the
    horizon."""
    m = _matrix(h)
    u, v = float(px[0]), float(px[1])
    x_h, y_h, w = m @ np.array([u, v, 1.0])
    if not w > _W_EPS:
        return None
    x, y = x_h / w, y_h / w
    jac = np.array([[m[0, 0] - x * m[2, 0], m[0, 1] - x * m[2, 1]],
                    [m[1, 0] - y * m[2, 0], m[1, 1] - y * m[2, 1]]]) / w
    scale = float(np.linalg.svd(jac, compute_uv=False)[0])
    return scale * math.sqrt(float(rms_px) ** 2 + 1.0)
