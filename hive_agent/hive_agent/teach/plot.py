"""Pictures for the operator who teaches: a polar plot of one scan (in the scan's own frame), a coordinate grid
over a camera snapshot, a polygon over a snapshot, floor marks and their reprojections. OpenCV only."""
import math

import cv2
import numpy as np

SIZE = 900
CENTER = (450, 470)
RADIUS_PX = 400
INK, GRID, POINT, REGION, BASE = (30, 30, 30), (200, 200, 200), (200, 80, 20), (30, 30, 220), (40, 160, 40)


def _font(img, text, org, scale=0.5, color=INK, thick=1):
    cv2.putText(img, text, (int(org[0]), int(org[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _finite_ranges(message):
    out = []
    a0, inc = float(message["angle_min"]), float(message["angle_increment"])
    for i, r in enumerate(message["ranges"]):
        if isinstance(r, (int, float)) and not isinstance(r, bool) and math.isfinite(r) and r > 0:
            out.append((i, a0 + i * inc, float(r)))
    return out


def polar_png(message, path, *, title_lines, region=None, baseline=None, max_range_m=None):
    """Write a polar plot of one LaserScan mapping. Bearings are the scan's own angles in degrees: 0 to the right,
    counter-clockwise positive (up = +90). region: (bearing_from, bearing_to, d_min, d_max); baseline: [(beam,
    range)] drawn in green."""
    points = _finite_ranges(message)
    if max_range_m is None:
        far = sorted(r for _, _, r in points)
        max_range_m = max(1.0, math.ceil(far[int(0.95 * (len(far) - 1))] * 2) / 2) if far else 4.0
    scale = RADIUS_PX / max_range_m
    img = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    step = 0.5 if max_range_m <= 4 else 1.0
    ring = step
    while ring <= max_range_m + 1e-9:
        cv2.circle(img, CENTER, int(ring * scale), GRID, 1, cv2.LINE_AA)
        _font(img, f"{ring:g} m", (CENTER[0] + 3, CENTER[1] - ring * scale + 14), 0.4, (120, 120, 120))
        ring += step
    for deg in range(-180, 180, 30):
        a = math.radians(deg)
        end = (CENTER[0] + RADIUS_PX * math.cos(a), CENTER[1] - RADIUS_PX * math.sin(a))
        cv2.line(img, CENTER, (int(end[0]), int(end[1])), GRID, 1, cv2.LINE_AA)
        label = (CENTER[0] + (RADIUS_PX + 22) * math.cos(a) - 16, CENTER[1] - (RADIUS_PX + 22) * math.sin(a) + 5)
        _font(img, f"{deg:+d}", label, 0.45)
    if region is not None:
        b0, b1, d0, d1 = region
        span = (b1 - b0) % 360 or 360
        for d in (d0, d1):
            r = int(d * scale)
            cv2.ellipse(img, CENTER, (r, r), 0, -b0 - span, -b0, REGION, 2, cv2.LINE_AA)
        for b in (b0, b1):
            a = math.radians(b)
            p0 = (int(CENTER[0] + d0 * scale * math.cos(a)), int(CENTER[1] - d0 * scale * math.sin(a)))
            p1 = (int(CENTER[0] + d1 * scale * math.cos(a)), int(CENTER[1] - d1 * scale * math.sin(a)))
            cv2.line(img, p0, p1, REGION, 2, cv2.LINE_AA)
    a0, inc = float(message["angle_min"]), float(message["angle_increment"])
    for beam, r in baseline or ():
        if r is not None:
            a = a0 + beam * inc
            cv2.circle(img, (int(CENTER[0] + r * scale * math.cos(a)), int(CENTER[1] - r * scale * math.sin(a))), 4,
                       BASE, 1, cv2.LINE_AA)
    for _, a, r in points:
        if r <= max_range_m * 1.05:
            cv2.circle(img, (int(CENTER[0] + r * scale * math.cos(a)), int(CENTER[1] - r * scale * math.sin(a))), 2,
                       POINT, -1, cv2.LINE_AA)
    cv2.drawMarker(img, CENTER, INK, cv2.MARKER_CROSS, 14, 2)
    for k, line in enumerate(title_lines):
        _font(img, line, (12, 22 + 20 * k), 0.5)
    _write(path, img)


def grid_png(bgr, path, step=40):
    """The snapshot with a pixel grid (every step px, labelled every 2 steps): read vertices off it."""
    img = bgr.copy()
    h, w = img.shape[:2]
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h - 1), (0, 255, 255) if x % (2 * step) == 0 else (0, 160, 160), 1)
        if x % (2 * step) == 0:
            _font(img, str(x), (x + 2, 12), 0.38, (0, 0, 0))
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w - 1, y), (0, 255, 255) if y % (2 * step) == 0 else (0, 160, 160), 1)
        if y % (2 * step) == 0:
            _font(img, str(y), (2, y + 12), 0.38, (0, 0, 0))
    _write(path, img)


def polygon_png(bgr, polygon, path, label):
    img = bgr.copy()
    pts = np.round(np.asarray(polygon, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], True, (255, 0, 255), 2, cv2.LINE_AA)
    x, y = pts[:, 0, 0].min(), pts[:, 0, 1].min()
    _font(img, label, (x + 3, max(12, y - 4)), 0.5, (255, 0, 255))
    _write(path, img)


def marks_png(bgr, pixels, path, reprojected=None):
    """Floor marks numbered in pairing order (a magenta ring at each contact pixel); with reprojected (the typed
    coordinates through the fitted H, None for one behind the camera), a cyan cross and a line from the mark."""
    img = bgr.copy()
    for k, (u, v) in enumerate(pixels, 1):
        cv2.circle(img, (int(round(u)), int(round(v))), 6, (255, 0, 255), 1, cv2.LINE_AA)
        _font(img, str(k), (u + 7, v - 7), 0.45, (255, 0, 255))
    for (u, v), r in zip(pixels, reprojected or ()):
        if r is None:
            continue
        p, q = (int(round(u)), int(round(v))), (int(round(r[0])), int(round(r[1])))
        cv2.line(img, p, q, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(img, q, (255, 255, 0), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
    _write(path, img)


def place_png(gray, cell, yaw, path, title_lines):
    """The saved occupancy map (grey, row 0 = the map's top) scaled up, with the pose at cell (column, row) drawn
    as a dot and a heading arrow (map yaw, counter-clockwise from +x; image y points down)."""
    h, w = gray.shape[:2]
    k = max(1, min(8, math.ceil(600 / max(w, h))))
    img = cv2.cvtColor(cv2.resize(gray, (w * k, h * k), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    cx, cy = int(cell[0] * k + k // 2), int(cell[1] * k + k // 2)
    tip = (int(round(cx + 24 * math.cos(yaw))), int(round(cy - 24 * math.sin(yaw))))
    cv2.arrowedLine(img, (cx, cy), tip, (30, 30, 220), 2, cv2.LINE_AA, tipLength=0.35)
    cv2.circle(img, (cx, cy), 5, (30, 30, 220), -1, cv2.LINE_AA)
    pad = 18 * len(title_lines) + 8
    out = np.full((img.shape[0] + pad, max(img.shape[1], 480), 3), 255, dtype=np.uint8)
    out[pad:, :img.shape[1]] = img
    for i, line in enumerate(title_lines):
        _font(out, line, (6, 18 * (i + 1)), 0.45)
    _write(path, out)


def _write(path, img):
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")
