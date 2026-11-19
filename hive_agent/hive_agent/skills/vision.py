"""HSV blob detection for inspect_area: pure numpy + OpenCV, no ROS, no car.

Pipeline (find_blobs): mask the image to the area polygon -> HSV threshold of one colour profile (its hue bands
OR'd, so red can wrap around 0/179; saturation and value floors) -> morphological open, then close (a square
kernel) -> external contours -> blobs of at least min_blob_px pixels, left to right.

Every threshold is an argument: the skill takes them from arena/arena.<profile>.yaml (perception.inspect_area),
never from this module. Images are OpenCV BGR uint8 arrays (cv2.imdecode of the snapshot PNG); hue is OpenCV's
0..179."""
from dataclasses import dataclass

import cv2
import numpy as np

HUE_MAX = 179


@dataclass(frozen=True)
class HsvProfile:
    """One colour: inclusive hue bands (OpenCV 0..179) OR'd, and the saturation / value floors (0..255)."""

    hue: tuple
    s_min: int
    v_min: int

    def __post_init__(self):
        bands = tuple(tuple(band) for band in self.hue)
        if not bands:
            raise ValueError("an HSV profile needs at least one hue band")
        for band in bands:
            if len(band) != 2 or not all(_is_int(h) for h in band) or not 0 <= band[0] <= band[1] <= HUE_MAX:
                raise ValueError(f"hue band {band!r} must be [lo, hi] integers with 0 <= lo <= hi <= {HUE_MAX}")
        for name in ("s_min", "v_min"):
            value = getattr(self, name)
            if not _is_int(value) or not 0 <= value <= 255:
                raise ValueError(f"{name} must be an integer 0..255, got {value!r}")
        object.__setattr__(self, "hue", bands)


@dataclass(frozen=True)
class Blob:
    """One detected blob: centroid (image moments), contact point (its lowest row at the centroid's x: where it
    meets the floor), area in pixels and confidence = solidity (contour area / convex hull area, a shape measure,
    not a probability)."""

    centroid_px: tuple
    contact_px: tuple
    area_px: float
    confidence: float


def _is_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _polygon(polygon):
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.isfinite(pts).all():
        raise ValueError(f"a polygon needs at least 3 finite [x, y] vertices, got {polygon!r}")
    return pts


def polygon_area_px(polygon):
    """Area of a simple polygon in square pixels (shoelace)."""
    pts = _polygon(polygon)
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def contains(polygon, point):
    """Whether point (x, y) lies inside polygon or on its edge."""
    pts = _polygon(polygon).astype(np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(pts, (float(point[0]), float(point[1])), False) >= 0


def locate(point, polygons):
    """The id of the smallest polygon (by area) that contains point, else None. polygons: id -> vertices."""
    hits = [(polygon_area_px(poly), pid) for pid, poly in polygons.items() if contains(poly, point)]
    return min(hits)[1] if hits else None


def color_mask(bgr, profile):
    """uint8 mask (255 = the profile's colour) of a BGR image."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in profile.hue:
        band = cv2.inRange(hsv, np.array([lo, profile.s_min, profile.v_min], dtype=np.uint8),
                           np.array([hi, 255, 255], dtype=np.uint8))
        mask = cv2.bitwise_or(mask, band)
    return mask


def find_blobs(bgr, area_polygon, profile, *, kernel_px, min_blob_px):
    """Blobs of profile's colour inside area_polygon with at least min_blob_px pixels, ordered left to right."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("bgr must be an HxWx3 uint8 image")
    if not _is_int(kernel_px) or kernel_px < 1:
        raise ValueError(f"kernel_px must be an integer >= 1, got {kernel_px!r}")
    if not isinstance(min_blob_px, (int, float)) or isinstance(min_blob_px, bool) or not min_blob_px > 0:
        raise ValueError(f"min_blob_px must be a number > 0, got {min_blob_px!r}")
    area = np.zeros(bgr.shape[:2], dtype=np.uint8)
    cv2.fillPoly(area, [np.round(_polygon(area_polygon)).astype(np.int32)], 255)
    mask = cv2.bitwise_and(color_mask(bgr, profile), area)
    kernel = np.ones((kernel_px, kernel_px), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    blobs = [blob for blob in (_blob(c, mask) for c in contours) if blob.area_px >= min_blob_px]
    return sorted(blobs, key=lambda b: (b.centroid_px[0], b.centroid_px[1]))


def _blob(contour, mask):
    x, y, w, h = cv2.boundingRect(contour)
    region = np.zeros_like(mask)
    cv2.drawContours(region, [contour], -1, 255, thickness=cv2.FILLED)
    region = cv2.bitwise_and(region, mask)
    ys, xs = np.nonzero(region[y:y + h, x:x + w])
    area = float(len(xs))
    if area == 0:
        return Blob((float(x), float(y)), (float(x), float(y)), 0.0, 0.0)
    cx, cy = float(xs.mean() + x), float(ys.mean() + y)
    hull = cv2.contourArea(cv2.convexHull(contour))
    solidity = min(1.0, cv2.contourArea(contour) / hull) if hull > 0 else 0.0
    return Blob((round(cx, 2), round(cy, 2)), (round(cx, 2), float(ys.max() + y)), area, round(solidity, 3))
