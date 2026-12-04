"""Follow one detection at frame rate (B2): an OpenCV CSRT (or KCF) tracker, seeded by a detection and re-seeded by
the detector every reseed_s seconds (policy perception.track.reseed_s).

A re-seed takes the detection of the track's query that overlaps the tracker's box most; it must reach min_iou
(policy perception.track.min_iou), else the track is lost: a tracker that drifted off its object is never
re-anchored on another one. A tracker update that fails also loses the track. A lost track stays lost until a new
start. Boxes are (x0, y0, x1, y1) in pixels.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2

KINDS = ("csrt", "kcf")


def make_cv_tracker(kind: str):
    """A new OpenCV tracker of kind csrt or kcf; RuntimeError when this OpenCV has no tracking module."""
    if kind not in KINDS:
        raise ValueError(f"tracker kind must be one of {KINDS}, got {kind!r}")
    name = f"Tracker{kind.upper()}_create"
    for module in (cv2, getattr(cv2, "legacy", None)):
        factory = getattr(module, name, None) if module is not None else None
        if factory is not None:
            return factory()
    raise RuntimeError(f"OpenCV {cv2.__version__} has no {name} (the tracking module is in opencv-contrib-python, "
                       f"requirements-perception.txt; Ubuntu's python3-opencv has it)")


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def best_match(box, candidates, min_iou: float):
    """(index, iou) of the candidate box overlapping `box` most, or (None, best iou) below min_iou."""
    best, best_iou = None, 0.0
    for i, cand in enumerate(candidates):
        value = iou(box, cand)
        if value > best_iou:
            best, best_iou = i, value
    return (best, best_iou) if best is not None and best_iou >= min_iou else (None, best_iou)


@dataclass(frozen=True)
class TrackStatus:
    state: str              # "tracking" | "lost" | "stopped"
    bbox: tuple | None
    why: str | None
    seeded_at: float | None  # the time (s) of the last seed or re-seed
    updates: int


class Tracker:
    """One followed object. Not thread-safe: the caller serialises start / update / reseed."""

    def __init__(self, kind: str, reseed_s: float, min_iou: float):
        if not reseed_s > 0:
            raise ValueError(f"reseed_s must be > 0, got {reseed_s!r}")
        make_cv_tracker(kind)  # refuse now, not at the first start
        self.kind, self.reseed_s, self.min_iou = kind, reseed_s, min_iou
        self._cv = None
        self.status = TrackStatus("stopped", None, None, None, 0)

    def start(self, frame, bbox, t: float) -> TrackStatus:
        self._seed(frame, bbox, t, updates=0)
        return self.status

    def _seed(self, frame, bbox, t, updates):
        x0, y0, x1, y1 = (int(round(v)) for v in bbox)
        if x1 - x0 < 2 or y1 - y0 < 2:
            raise ValueError(f"a tracked box must be at least 2 px wide and high, got {bbox!r}")
        self._cv = make_cv_tracker(self.kind)
        self._cv.init(frame, (x0, y0, x1 - x0, y1 - y0))
        self.status = TrackStatus("tracking", (float(x0), float(y0), float(x1), float(y1)), None, t, updates)

    def stop(self) -> TrackStatus:
        self._cv = None
        self.status = TrackStatus("stopped", None, None, None, self.status.updates)
        return self.status

    def _lose(self, why: str) -> TrackStatus:
        self._cv = None
        self.status = TrackStatus("lost", self.status.bbox, why, self.status.seeded_at, self.status.updates)
        return self.status

    def update(self, frame) -> TrackStatus:
        """One frame. Only a tracking track moves."""
        if self.status.state != "tracking":
            return self.status
        ok, (x, y, w, h) = self._cv.update(frame)
        if not ok or w <= 0 or h <= 0:
            return self._lose("the tracker lost the object")
        bbox = (float(x), float(y), float(x + w), float(y + h))
        self.status = TrackStatus("tracking", bbox, None, self.status.seeded_at, self.status.updates + 1)
        return self.status

    def reseed_due(self, t: float) -> bool:
        return self.status.state == "tracking" and t - self.status.seeded_at >= self.reseed_s

    def reseed(self, frame, candidates, t: float) -> TrackStatus:
        """Re-seed on the candidate (detector boxes of the track's query on this frame) that overlaps most."""
        if self.status.state != "tracking":
            return self.status
        index, value = best_match(self.status.bbox, candidates, self.min_iou)
        if index is None:
            return self._lose(f"re-seed: no detection overlaps the tracked box by iou >= {self.min_iou:g} "
                              f"(best {value:.2f} of {len(candidates)})")
        self._seed(frame, candidates[index], t, self.status.updates)
        return self.status
