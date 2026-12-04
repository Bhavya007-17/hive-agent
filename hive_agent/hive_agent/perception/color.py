"""Generic colour names (B2): one table for every robot and arena, and colour words in a query.

The table names a pixel by its HSV value (OpenCV: hue 0..179 = degrees / 2, saturation and value 0..255):

    black    value < 50
    white    saturation < 60 and value >= 190
    grey     saturation < 60 (and not black or white)
    brown    an orange hue whose value < 160 or saturation < 140 (dark or dull orange: cardboard, wood)
    red      hue < 8 or hue >= 170     (0-16 and 340-360 degrees)
    orange   8 <= hue < 22             (16-44 degrees)
    yellow   22 <= hue < 35            (44-70 degrees)
    green    35 <= hue < 80            (70-160 degrees)
    cyan     80 <= hue < 100           (160-200 degrees)
    blue     100 <= hue < 130          (200-260 degrees)
    purple   130 <= hue < 150          (260-300 degrees)
    pink     150 <= hue < 170          (300-340 degrees)

It is a definition of the words, the sectors of the colour wheel, not a measurement and not tuned to any scene
(DECISIONS B2). Whether a detection "is red" is the share of its region's pixels named red against the policy
vision.colour_name_share.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

NAMES = ("black", "white", "grey", "brown", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
ACHROMATIC = ("black", "white", "grey")
SYNONYMS = {"gray": "grey", "violet": "purple", "magenta": "pink"}
_INDEX = {name: i for i, name in enumerate(NAMES)}

BLACK_V_MAX = 50          # value below: black
ACHROMATIC_S_MAX = 60     # saturation below: white or grey
WHITE_V_MIN = 190         # an achromatic pixel at least this bright: white
BROWN_V_MAX = 160         # an orange hue darker than this ...
BROWN_S_MAX = 140         # ... or duller than this: brown
# chromatic hue sectors, OpenCV hue (degrees / 2): (name, lo inclusive, hi exclusive); red wraps around 0
HUE_SECTORS = (("red", 0, 8), ("orange", 8, 22), ("yellow", 22, 35), ("green", 35, 80), ("cyan", 80, 100),
               ("blue", 100, 130), ("purple", 130, 150), ("pink", 150, 170), ("red", 170, 180))


@dataclass(frozen=True)
class ColourName:
    """The dominant colour name of a region, its share of the region's pixels, and every name's share."""

    name: str | None
    share: float
    shares: dict
    pixels: int


def _hue_lut() -> np.ndarray:
    lut = np.zeros(180, dtype=np.uint8)
    for name, lo, hi in HUE_SECTORS:
        lut[lo:hi] = _INDEX[name]
    return lut


_HUE_LUT = _hue_lut()


def name_pixels(rgb: np.ndarray) -> np.ndarray:
    """The colour name index (into NAMES) of every pixel of an RGB uint8 image (H, W, 3) or pixel list (N, 3)."""
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.shape[-1] != 3 or rgb.ndim not in (2, 3):
        raise ValueError(f"name_pixels needs RGB uint8 pixels (..., 3), got {rgb.dtype} {rgb.shape}")
    flat = rgb.reshape(-1, 1, 3)
    hsv = cv2.cvtColor(flat, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    names = _HUE_LUT[np.minimum(h, 179)]
    orange = names == _INDEX["orange"]
    names = np.where(orange & ((v < BROWN_V_MAX) | (s < BROWN_S_MAX)), _INDEX["brown"], names)
    achromatic = s < ACHROMATIC_S_MAX
    names = np.where(achromatic, np.where(v >= WHITE_V_MIN, _INDEX["white"], _INDEX["grey"]), names)
    names = np.where(v < BLACK_V_MAX, _INDEX["black"], names)
    return names.reshape(rgb.shape[:-1]).astype(np.uint8)


def name_region(rgb: np.ndarray) -> ColourName:
    """The dominant colour name of a region (RGB uint8, any shape (..., 3)) and its share; None for no pixels."""
    if np.asarray(rgb).size == 0:
        return ColourName(None, 0.0, {}, 0)
    names = name_pixels(rgb).ravel()
    counts = np.bincount(names, minlength=len(NAMES))
    shares = {NAMES[i]: round(float(c) / names.size, 4) for i, c in enumerate(counts) if c}
    top = int(np.argmax(counts))
    return ColourName(NAMES[top], round(float(counts[top]) / names.size, 4), shares, int(names.size))


def inner_box(bbox, frac: float, width: int, height: int) -> tuple:
    """The centred part of bbox (x0, y0, x1, y1; pixels, x1 / y1 exclusive) with frac of its width and height,
    clipped to the image, as integer slice bounds (x0, y0, x1, y1); at least one pixel when bbox meets the image."""
    if not 0 < frac <= 1:
        raise ValueError(f"inner frac must be in (0, 1], got {frac!r}")
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"bbox must have x1 > x0 and y1 > y0, got {bbox!r}")
    cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * frac / 2, (y1 - y0) * frac / 2
    ix0, iy0 = max(0, int(np.floor(cx - hw))), max(0, int(np.floor(cy - hh)))
    ix1, iy1 = min(width, max(ix0 + 1, int(np.ceil(cx + hw)))), min(height, max(iy0 + 1, int(np.ceil(cy + hh))))
    return ix0, iy0, ix1, iy1


def box_colour(rgb: np.ndarray, bbox, frac: float) -> ColourName:
    """name_region of the inner part (frac of width and height) of bbox in an RGB image."""
    x0, y0, x1, y1 = inner_box(bbox, frac, rgb.shape[1], rgb.shape[0])
    return name_region(rgb[y0:y1, x0:x1])


@dataclass(frozen=True)
class Query:
    """A text query split into its colour word (a NAMES entry or None) and the noun phrase the detector runs on."""

    text: str
    colour: str | None
    noun: str


_WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")


def parse_query(text) -> Query:
    """Query of a text like "red box" or "box". ValueError for an empty text, no noun phrase, or two colour words."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"a query must be a non-empty text, got {text!r}")
    words = _WORD.findall(text.lower())
    colours = [SYNONYMS.get(w, w) for w in words if SYNONYMS.get(w, w) in NAMES]
    if len(set(colours)) > 1:
        raise ValueError(f"query {text!r} names more than one colour ({', '.join(dict.fromkeys(colours))}): "
                         f"one colour per query")
    rest = [w for w in words if SYNONYMS.get(w, w) not in NAMES and w not in ("a", "an", "the")]
    if not rest:
        raise ValueError(f"query {text!r} has no noun phrase to detect (a colour alone is not an object)")
    return Query(text.strip(), colours[0] if colours else None, " ".join(rest))


def colour_passes(colour: ColourName, wanted: str, min_share: float) -> bool:
    """Whether a region's dominant colour is `wanted` with a share of at least min_share."""
    return colour.name == wanted and colour.share >= min_share
