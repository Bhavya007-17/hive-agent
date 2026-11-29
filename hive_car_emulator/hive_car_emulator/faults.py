"""Fault registry of the emulator (pure Python, no ROS): which emulated fault covers which car, until when.

The faults are those of the control channel (COMMON2 contract 4, plus gripper_stuck from A11). A fault is
keyed by (name, car); starting it again replaces it. Expiry is in simulated seconds and the registry never reads a clock: every call that
needs "now" gets the current simulated time from the caller. A fault started without a duration lasts until
it is cleared. One lock guards every method; what a read returns is a copy. Faults are emulator state, for
test scripts: an agent only ever sees their effect on the emulated topics.
"""
from __future__ import annotations

import copy
import math
import threading
from dataclasses import dataclass
from typing import Any, Optional, Tuple

FAULT_NAMES = ("scan_stale", "camera_blackout", "link_drop", "manual_publisher", "gripper_stuck")


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _check_now(now) -> float:
    if not _is_number(now):
        raise ValueError(f"now must be a finite number of simulated seconds, got {now!r}")
    return float(now)


@dataclass(frozen=True)
class Fault:
    """One running fault; until is simulated time (None: until cleared); details are its extra arguments."""

    name: str
    car: str
    until: Optional[float]
    details: Tuple[Tuple[str, Any], ...] = ()

    def covers(self, now: float) -> bool:
        return self.until is None or now < self.until

    def detail(self, key: str):
        """A copy of one detail; KeyError when the fault was started without it."""
        for name, value in self.details:
            if name == key:
                return copy.deepcopy(value)
        known = ", ".join(name for name, _ in self.details) or "none"
        raise KeyError(f"fault {self.name!r} on car {self.car!r} has no detail {key!r} (has: {known})")

    def as_dict(self) -> dict:
        """JSON-able: name, car, until and every detail (copied)."""
        return {"name": self.name, "car": self.car, "until": self.until, **copy.deepcopy(dict(self.details))}


class FaultRegistry:
    """The running faults; thread-safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self._faults = {}

    def start(self, name: str, car: str, now: float, duration_s: Optional[float] = None, **details) -> Fault:
        """Start (or restart) fault `name` on `car` at simulated time `now`; ValueError for a bad argument."""
        if name not in FAULT_NAMES:
            raise ValueError(f"unknown fault {name!r}; known faults: {', '.join(FAULT_NAMES)}")
        if not isinstance(car, str) or not car:
            raise ValueError(f"car must be a non-empty string, got {car!r}")
        start = _check_now(now)
        if duration_s is not None and not (_is_number(duration_s) and duration_s > 0):
            raise ValueError(f"duration_s must be a finite number > 0 of simulated seconds, got {duration_s!r}")
        until = None if duration_s is None else start + float(duration_s)
        fault = Fault(name, car, until, tuple(sorted(copy.deepcopy(details).items())))
        with self._lock:
            self._faults = {**self._faults, (name, car): fault}
        return fault

    def active(self, name: str, car: str, now: float) -> Optional[Fault]:
        """The fault `name` covering `car` at `now`, else None."""
        now = _check_now(now)
        with self._lock:
            fault = self._faults.get((name, car))
        return fault if fault is not None and fault.covers(now) else None

    def clear(self, name: Optional[str] = None, car: Optional[str] = None) -> Tuple[Fault, ...]:
        """End every fault matching name and car (None matches all); returns the ended faults, sorted."""
        with self._lock:
            ended = [f for f in self._faults.values() if name in (None, f.name) and car in (None, f.car)]
            self._faults = {key: f for key, f in self._faults.items() if f not in ended}
        return tuple(sorted(ended, key=lambda f: (f.name, f.car)))

    def expire(self, now: float) -> Tuple[Fault, ...]:
        """Remove and return the faults whose time is up at `now`, sorted; each is returned once."""
        now = _check_now(now)
        with self._lock:
            ended = [f for f in self._faults.values() if not f.covers(now)]
            self._faults = {key: f for key, f in self._faults.items() if f.covers(now)}
        return tuple(sorted(ended, key=lambda f: (f.name, f.car)))

    def snapshot(self, now: float) -> list:
        """The faults covering their car at `now`, as JSON-able dicts sorted by (name, car)."""
        now = _check_now(now)
        with self._lock:
            faults = list(self._faults.values())
        return [f.as_dict() for f in sorted(faults, key=lambda f: (f.name, f.car)) if f.covers(now)]
