"""The peer localizer's whole behaviour as pure functions on frozen values (phase A10, docs/TRACKING.md).

hive_car_stack.peer_localizer wires this module to ROS (two rclpy contexts: the observer's domain and the tracked
car's). Nothing here reads a clock, does I/O or imports ROS: every time is an argument (seconds on one clock: the
scan's stamp and the arrival times of the other inputs), so every rule is testable on recorded scans.

    params_from_dict(data) -> LocalizerParams          hive.track-params.v1 (scripts/track_params.py); refuses
    start(params, static_map, initial, lease_epoch, t) a new, unconfirmed track at the operator's pose
    on_observer_localization(s, ok, epoch, t)          the observer's /hive/localization_state, arrival time t
    on_observer_guard(s, mode, t)                      the observer's /hive/guard_state
    on_cmd(s, v, w, t)                                 the tracked car's /cmd_vel (its guard's output)
    on_scan(s, scan, t) -> (s, pose | None)            one observer scan in the map frame (track_core.ScanPoints)
                                                       measured at t; pose: the update to publish, only when ok
    tick(s, now) -> s                                  the track coasted to now (lost after the coast limit)
    judge(s, now) -> (ok, reason)                      the ok rule (track_core.ok_rule) at now
    tf_pose(s, now) -> (x, y, yaw, v, w) | None        the EKF predicted to now, only when ok
    forward_nav(s, now) -> bool                        Nav2's velocity may pass to the guard (only when ok)
    localization_doc / track_state_doc / lease_doc     the three documents the localizer publishes
    nav_grid(grid, ...)                                the tracked car's static map for its Nav2 (map_server)
    pgm_bytes(grid), map_yaml(grid, image)             that map as map_saver writes one

Never a pose while not ok: on_scan, tf_pose and forward_nav each judge the ok rule at their own time.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from hive_car_stack import track_core as tc

SCHEMA = "hive.track-params.v1"
STATE_KEYS = ("ok", "epoch", "age_s")  # hive_car_stack.pose_publisher.STATE_KEYS: the same document
TRACK_STATE_SCHEMA = "hive.track-state.v1"
LEASE_KEYS = ("tracked", "epoch", "since")
PGM_OCCUPIED, PGM_FREE, PGM_UNKNOWN = 0, 254, 205  # map_saver trinary
OCCUPIED_THRESH, FREE_THRESH = 0.65, 0.25


class LocalizerParamsError(ValueError):
    """A params document the localizer must refuse; the message says what to fix."""


def _num(value, name, positive=True):
    if not (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)):
        raise LocalizerParamsError(f"{name} must be a finite number, got {value!r}")
    if positive and not value > 0:
        raise LocalizerParamsError(f"{name} must be > 0, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class LocalizerParams:
    tracked_id: str
    observer_id: str
    track: tc.TrackParams
    confirm: tc.ConfirmParams
    observer_box: tc.Box
    boundary: tuple  # the arena's x_min, y_min, x_max, y_max
    clearance_m: float
    clear_margin_m: float
    strip_m: float  # the confirm drive's strip ahead: 1.5 x the commanded distance
    strip_margin_m: float = 0.05
    fresh_s: float = 1.0  # the observer's localization_state and guard_state: at most this old
    cmd_stale_s: float = 0.25  # a /cmd_vel older than this predicts zero (the guard republishes at 10 Hz)
    initial_sigma_xy: float = 0.10
    initial_sigma_yaw: float = 0.3


def params_from_dict(data):
    """LocalizerParams of a hive.track-params.v1 document (scripts/track_params.py). Raises LocalizerParamsError."""
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise LocalizerParamsError(f"not a {SCHEMA} document")
    try:
        tracked, observer = data["tracked"], data["observer"]
        tb, ob, tr = data["tracked_box"], data["observer_box"], data["tracking"]
        box = tc.Box(_num(tb["length_m"], "tracked_box.length_m"), _num(tb["width_m"], "tracked_box.width_m"))
        obox = tc.Box(_num(ob["length_m"], "observer_box.length_m"), _num(ob["width_m"], "observer_box.width_m"))
        rate = _num(tr["scan_rate_hz"], "tracking.scan_rate_hz")
        coast_scans = tr["coast_scans"]
        if not (isinstance(coast_scans, int) and not isinstance(coast_scans, bool) and coast_scans >= 1):
            raise LocalizerParamsError(f"tracking.coast_scans must be an integer >= 1, got {coast_scans!r}")
        track = tc.TrackParams(
            box=box, cluster=tc.ClusterParams(noise_sigma_m=_num(tr["noise_sigma_m"], "tracking.noise_sigma_m")),
            coast_s=coast_scans / rate, sigma_max_m=_num(tr["sigma_max_m"], "tracking.sigma_max_m"))
        strip = 1.5 * _num(tr["confirm_v_mps"], "tracking.confirm_v_mps") * _num(tr["confirm_s"],
                                                                                 "tracking.confirm_s")
        b = data["boundary"]
        boundary = tuple(_num(b[k], f"boundary.{k}", positive=False) for k in ("x_min", "y_min", "x_max", "y_max"))
        if not (boundary[2] > boundary[0] and boundary[3] > boundary[1]):
            raise LocalizerParamsError(f"boundary must have x_max > x_min and y_max > y_min, got {b}")
        return LocalizerParams(
            tracked_id=str(tracked["id"]), observer_id=str(observer["id"]), track=track, confirm=tc.ConfirmParams(),
            observer_box=obox, boundary=boundary, clearance_m=_num(tr["clearance_m"], "tracking.clearance_m"),
            clear_margin_m=_num(tr["clear_margin_m"], "tracking.clear_margin_m"), strip_m=strip,
            fresh_s=_num(tr["fresh_s"], "tracking.fresh_s"))
    except (KeyError, TypeError) as exc:
        raise LocalizerParamsError(f"{SCHEMA}: missing or malformed {exc}") from None
    except ValueError as exc:
        if isinstance(exc, LocalizerParamsError):
            raise
        raise LocalizerParamsError(str(exc)) from None


# ------------------------------------------------------------------------------------------------ the state


@dataclass(frozen=True)
class LocState:
    params: LocalizerParams
    static_map: tc.StaticMap
    track: tc.TrackState
    lease_epoch: int
    confirm: tc.ConfirmMonitor = field(default_factory=tc.ConfirmMonitor)
    obs_loc: Optional[tuple] = None  # (ok, epoch, arrival)
    obs_guard: Optional[tuple] = None  # (mode, arrival, the mode before this estop run or None)
    cmd: tuple = (0.0, 0.0)
    cmd_t: Optional[float] = None
    last_obs: Optional[tc.Observation] = None
    last_confirm: Optional[tc.ConfirmResult] = None


def start(params, static_map, initial, lease_epoch, t):
    """A new, unconfirmed track at the operator's initial pose (x, y, yaw) at time t, the lease in lease_epoch."""
    if not (isinstance(lease_epoch, int) and not isinstance(lease_epoch, bool) and lease_epoch >= 0):
        raise ValueError(f"lease_epoch must be an integer >= 0, got {lease_epoch!r}")
    track = tc.initial_state(initial, t, sigma_xy=params.initial_sigma_xy, sigma_yaw=params.initial_sigma_yaw)
    return LocState(params, static_map, track, lease_epoch, confirm=tc.ConfirmMonitor(params.confirm))


def on_observer_localization(s, ok, epoch, t):
    return replace(s, obs_loc=(ok is True, epoch if isinstance(epoch, int) and not isinstance(epoch, bool) else None,
                               float(t)))


def on_observer_guard(s, mode, t):
    mode, t, prev = mode if isinstance(mode, str) else None, float(t), s.obs_guard
    before = None
    if mode == "estop" and prev is not None and t - prev[1] <= s.params.fresh_s:
        before = prev[2] if prev[0] == "estop" else prev[0]
    return replace(s, obs_guard=(mode, t, before))


def _use_cmd(s, t):
    """The commanded twist to predict with at t: the last /cmd_vel, zero when none or older than cmd_stale_s."""
    if s.cmd_t is None or t - s.cmd_t > s.params.cmd_stale_s:
        return 0.0, 0.0
    return s.cmd


def _predict(s, t):
    return tc.predict(s.track, t, _use_cmd(s, t), s.params.track)


def on_cmd(s, v, w, t):
    track = _predict(s, t)
    confirm = s.confirm.on_time(t).on_cmd(t, float(v), float(w), float(track.x[tc.IYAW]))
    return replace(s, track=track, confirm=confirm, cmd=(float(v), float(w)), cmd_t=float(t))


def _after_loss(s, track, confirm):
    """A track that just went lost drops its command episode and the samples before it: measurements after a
    re-acquisition may be of another body, so no episode spanning the loss confirms."""
    if track.lost and not s.track.lost:
        return tc.ConfirmMonitor(s.params.confirm)
    return confirm


def _confirmed(s, track, confirm):
    """(track, confirm, last result): a passed episode confirms a track that is neither lost nor ambiguous."""
    result = confirm.result
    if result is None:
        return track, confirm, s.last_confirm
    if result.passed and not track.lost and not track.ambiguous:
        track = replace(track, confirmed=True)
    return track, replace(confirm, result=None), result


def on_scan(s, scan, t):
    """(state, pose): the scan observed at t; pose = (t, x, y, yaw) of the measurement update when the localizer is
    ok after it, else None."""
    track = _predict(s, t)
    track, ob = tc.observe(track, scan, s.static_map, s.params.track, t)
    confirm = _after_loss(s, track, s.confirm.on_time(t)).on_measurement(t, ob.z, ob.ambiguous)
    track, confirm, result = _confirmed(s, track, confirm)
    s = replace(s, track=track, confirm=confirm, last_obs=ob, last_confirm=result)
    ok, _ = judge(s, t)
    if ok and ob.z is not None:
        x, y, yaw = track.pose
        return s, (float(t), x, y, yaw)
    return s, None


def tick(s, now):
    """The track coasted to now: lost (and unconfirmed) once its last update is older than the coast limit."""
    track = tc.coast(s.track, now, s.params.track)
    return replace(s, track=track, confirm=_after_loss(s, track, s.confirm.on_time(now)))


def observer_view(s, now):
    """The observer's state as the ok rule sees it at now."""
    loc, guard = s.obs_loc, s.obs_guard
    return tc.ObserverView(
        localization_ok=None if loc is None else loc[0], localization_epoch=None if loc is None else loc[1],
        localization_age_s=None if loc is None else now - loc[2],
        guard_mode=None if guard is None else guard[0], guard_age_s=None if guard is None else now - guard[1],
        guard_before_estop=None if guard is None else guard[2])


def judge(s, now):
    """(ok, reason) of the ok rule at now; the track is coasted to now first (a state is never ok by being old)."""
    track = tc.coast(s.track, now, s.params.track)
    return tc.ok_rule(observer_view(s, now), s.lease_epoch, track, s.params.fresh_s, s.params.track)


def tf_pose(s, now):
    """(x, y, yaw, v, w) predicted to now when ok at now, else None (no TF, no /odom)."""
    ok, _ = judge(s, now)
    if not ok:
        return None
    x = _predict(s, now).x
    return float(x[tc.IX]), float(x[tc.IY]), float(x[tc.IYAW]), float(x[tc.IV]), float(x[tc.IW])


def forward_nav(s, now):
    """Nav2's velocity passes to the tracked car's guard only while ok: Nav2 keeps steering on the last TF it has,
    so a stale pose alone would not stop it."""
    return judge(s, now)[0]


# ------------------------------------------------------------------------------------------------ documents


def age_s(s, now):
    return None if s.track.updates == 0 else max(0.0, now - s.track.last_update)


def localization_doc(s, now):
    """The /hive/localization_state document: exactly {ok, epoch, age_s} (as hive_car_stack.pose_publisher);
    epoch is the lease's (the observer's epoch the poses are in)."""
    ok, _ = judge(s, now)
    age = age_s(s, now)
    return {"ok": bool(ok), "epoch": int(s.lease_epoch), "age_s": None if age is None else round(age, 3)}


def strip_free(s):
    """The confirm drive's strip ahead of the current estimate is free on the static map and in the arena."""
    p = s.params
    return bool(tc.strip_free(s.static_map, p.track.box, s.track.pose, p.strip_m, p.strip_margin_m))


def track_state_doc(s, now):
    """/hive/track_state: why the localizer is or is not ok, never the pose (an unconfirmed estimate stays here)."""
    ok, reason = judge(s, now)
    track = tc.coast(s.track, now, s.params.track)
    ob, res = s.last_obs, s.last_confirm
    age = age_s(s, now)
    return {
        "schema": TRACK_STATE_SCHEMA, "tracked": s.params.tracked_id, "observer": s.params.observer_id,
        "ok": bool(ok), "reason": reason, "epoch": int(s.lease_epoch), "confirmed": bool(track.confirmed),
        "strip_free": strip_free(s), "strip_m": round(s.params.strip_m, 4), "lost": bool(track.lost),
        "ambiguous": bool(track.ambiguous), "updates": int(track.updates),
        "age_s": None if age is None else round(age, 3), "sigma_xy_m": round(track.sigma_xy, 4),
        "candidates": None if ob is None else int(ob.candidates),
        "confirm": None if res is None else {"passed": bool(res.passed), "ratio": round(res.ratio, 3),
                                             "lateral": round(res.lateral, 3),
                                             "commanded_m": round(res.commanded_m, 4),
                                             "measured_m": round(res.measured_m, 4), "reason": res.reason},
    }


def lease_doc(s, since_wall):
    return {"tracked": s.params.tracked_id, "epoch": int(s.lease_epoch), "since": round(float(since_wall), 3)}


def text(doc):
    return json.dumps(doc, separators=(",", ":"))


# ------------------------------------------------------------------------------------------------ maps


def grid_of(width, height, resolution, origin_x, origin_y, origin_yaw, data):
    """A track_core.Grid of an OccupancyGrid's fields; a rotated map is refused (the arena frame has yaw 0)."""
    if abs(origin_yaw) > 1e-6:
        raise ValueError(f"the observer's map origin has yaw {origin_yaw}; only yaw 0 is supported")
    arr = np.asarray(data, dtype=np.int16).reshape(int(height), int(width))
    return tc.Grid(arr, float(resolution), float(origin_x), float(origin_y))


def nav_grid(grid, tracked_box, initial, clear_margin_m, observer_box, observer_pose, observer_margin_m=0.0):
    """The tracked car's static map: the observer's map with the tracked car's own footprint at its initial pose
    cleared (it stood there while the observer mapped) and the parked observer's footprint stamped in (a car does
    not see itself, so its own map lacks it)."""
    cleared = tc.clear_box(grid, tracked_box, initial, clear_margin_m)
    return tc.stamp_box(cleared, observer_box, observer_pose, observer_margin_m)


def pgm_bytes(grid):
    """A binary PGM as map_saver writes one (trinary: occupied 0, free 254, unknown 205; top row = highest y)."""
    data = grid.data
    img = np.full(data.shape, PGM_UNKNOWN, dtype=np.uint8)
    img[(data >= 0) & (data <= int(FREE_THRESH * 100))] = PGM_FREE
    img[data >= int(OCCUPIED_THRESH * 100)] = PGM_OCCUPIED
    h, w = data.shape
    return f"P5\n{w} {h}\n255\n".encode("ascii") + np.flipud(img).tobytes()


def map_yaml(grid, image):
    return {"image": image, "mode": "trinary", "resolution": grid.resolution,
            "origin": [grid.origin_x, grid.origin_y, 0.0], "negate": 0, "occupied_thresh": OCCUPIED_THRESH,
            "free_thresh": FREE_THRESH}
