"""Tests for hive_car_stack.localizer_core (phase A10, docs/TRACKING.md) on the recorded emulator scans with truth
(track_fixture). Bad cases first: never a pose, a TF or a forwarded nav command while not ok, whatever made it not
ok (a track that never confirms, the observer moving, its epoch changing, its localization going stale, the car
hidden)."""
import dataclasses
import math

import numpy as np
import pytest

import track_fixture as fx
from hive_car_stack import localizer_core as lc
from hive_car_stack import track_core as tc

EPOCH = 4


@pytest.fixture(scope="module")
def doc():
    return fx.load_recording()


def params(**overrides):
    base = dict(tracked_id="tracked", observer_id="observer", track=fx.params(), confirm=tc.ConfirmParams(),
                observer_box=tc.Box(0.26, 0.22), boundary=fx.boundary(), clearance_m=0.10, clear_margin_m=0.10,
                strip_m=1.5 * 0.25 * 0.3)
    base.update(overrides)
    return lc.LocalizerParams(**base)


# drive_behind_crate holds a 1.76 s wall-clock step at 2.22 s (systemd-resolved logged "Clock change detected"
# there, timesyncd running: KNOWN_FLAKES 2026-11-28), seen as a gap of scans and commands; a run with
# after=AFTER_CLOCK_STEP starts behind it, before the crate hides the car (4.58 s)
AFTER_CLOCK_STEP = 4.0


def run(doc, seg, initial=None, loc=lambda t: (True, EPOCH), guard=lambda t: "idle", confirmed=False, after=None):
    """Feed a segment through the localizer from the operator's pose (truth at the first scan used, or `initial`);
    at every event the observer's localization (loc(t): (ok, epoch), None = nothing arrives) and guard state
    (guard(t)) arrive first. after: start at the first scan at least this many seconds into the segment that is
    not the first after a clock step. Returns [(kind, t, state, pose, judge, tf, forward)]."""
    t_seg = seg["scans"][0]["tick_wall"]
    events = fx.events(seg)
    if after is not None:
        scans = [e[1] for e in events if e[0] == "scan"]
        start = next(t for prev, t in zip(scans, scans[1:]) if t - t_seg >= after and t - prev < 0.3)
        events = [e for e in events if e[1] >= start]
    first = next(e[1] for e in events if e[0] == "scan")
    pose0 = initial or fx.truth_at(seg, first, doc["tracked"])
    s = lc.start(params(), fx.static_map(), pose0, EPOCH, first - 1e-3)
    if confirmed:
        s = dataclasses.replace(s, track=dataclasses.replace(s.track, confirmed=True))
    out = []
    for kind, t, payload in events:
        got = loc(t)  # the observer's states arrive on their own timers: here at every event
        if got is not None:
            s = lc.on_observer_localization(s, got[0], got[1], t)
        mode = guard(t)
        if mode is not None:
            s = lc.on_observer_guard(s, mode, t)
        if kind == "cmd":
            s = lc.on_cmd(s, payload[0], payload[1], t)
            pose = None
        else:
            s, pose = lc.on_scan(s, fx.points_of(seg, payload, doc["observer"]), t)
        s = lc.tick(s, t)
        out.append((kind, t, s, pose, lc.judge(s, t), lc.tf_pose(s, t), lc.forward_nav(s, t)))
    return out


def _never_while_not_ok(rows):
    for kind, t, s, pose, (ok, reason), tf, fwd in rows:
        if not ok:
            assert pose is None and tf is None and fwd is False, (kind, t, reason)


# ------------------------------------------------------------------ bad cases first


def test_bad_a_track_on_the_wrong_heading_never_confirms_never_publishes(doc):
    """The operator's yaw off by pi: the commanded displacement points away from the measured one, the episode
    fails, the localizer never goes ok and never publishes a pose, a TF or a nav command."""
    seg = fx.segment(doc, "drive_corridor_east")
    x, y, yaw = fx.truth_at(seg, seg["scans"][0]["tick_wall"], doc["tracked"])
    rows = run(doc, seg, initial=(x, y, tc.wrap(yaw + math.pi)))
    assert not any(r[4][0] for r in rows)
    assert all(r[3] is None and r[5] is None and r[6] is False for r in rows)
    last = rows[-1][2]
    assert last.last_confirm is not None and not last.last_confirm.passed, last.last_confirm


@pytest.mark.parametrize("what, loc, guard, reason", [
    ("observer moving", lambda t0: (lambda t: (True, EPOCH)), lambda t0: (lambda t: "nav" if t > t0 else "idle"),
     "observer_moving"),
    ("observer epoch", lambda t0: (lambda t: (True, EPOCH + 1 if t > t0 else EPOCH)),
     lambda t0: (lambda t: "idle"), "observer_epoch"),
    ("observer lost", lambda t0: (lambda t: (False, EPOCH) if t > t0 else (True, EPOCH)),
     lambda t0: (lambda t: "idle"), "observer_lost"),
    ("observer stale", lambda t0: (lambda t: None if t > t0 else (True, EPOCH)),
     lambda t0: (lambda t: "idle"), "observer_lost"),
    ("guard stale", lambda t0: (lambda t: (True, EPOCH)), lambda t0: (lambda t: None if t > t0 else "idle"),
     "observer_moving"),
    ("observer drove, then estop", lambda t0: (lambda t: (True, EPOCH)),
     lambda t0: (lambda t: "idle" if t <= t0 else ("nav" if t < t0 + 0.3 else "estop")), "observer_moving"),
])
def test_bad_the_observer_side_makes_it_not_ok(doc, what, loc, guard, reason):
    """A confirmed track on drive_arc; halfway the observer's side goes bad: from then (stale inputs: after
    fresh_s) the localizer is not ok with that reason and publishes nothing."""
    seg = fx.segment(doc, "drive_arc")
    ts = [s["tick_wall"] for s in seg["scans"]]
    t0 = ts[len(ts) // 2]
    rows = run(doc, seg, loc=loc(t0), guard=guard(t0), confirmed=True)
    _never_while_not_ok(rows)
    before = [r for r in rows if r[1] < t0 and r[0] == "scan"]
    after = [r for r in rows if r[1] > t0 + 1.05]
    assert sum(r[4][0] for r in before) > 0.8 * len(before), what  # it was ok before
    assert after and all(r[4] == (False, reason) for r in after), (what, {r[4] for r in after})


def test_bad_an_estop_is_still_only_over_a_fresh_idle():
    """The view's guard_before_estop: the mode the guard left for the current estop run, None when that is unknown
    (no earlier state, an unreadable one, or one older than fresh_s)."""
    s = lc.start(params(), fx.static_map(), (1.0, 1.0, 0.0), EPOCH, 0.0)
    before = lambda st, now: lc.observer_view(st, now).guard_before_estop  # noqa: E731
    assert before(lc.on_observer_guard(s, "estop", 1.0), 1.0) is None  # nothing before it
    idle = lc.on_observer_guard(s, "idle", 1.0)
    held = lc.on_observer_guard(lc.on_observer_guard(idle, "estop", 1.5), "estop", 2.0)
    assert before(held, 2.0) == "idle"  # the run of estops keeps what it interrupted
    assert before(lc.on_observer_guard(idle, "estop", 1.0 + params().fresh_s + 0.1), 2.2) is None  # a gap
    drove = lc.on_observer_guard(lc.on_observer_guard(idle, "nav", 1.5), "estop", 2.0)
    assert before(drove, 2.0) == "nav"
    assert before(lc.on_observer_guard(lc.on_observer_guard(idle, None, 1.5), "estop", 2.0), 2.0) is None
    assert before(lc.on_observer_guard(held, "idle", 2.5), 2.5) is None  # not in an estop: nothing to carry


def test_an_estop_over_an_idle_observer_keeps_the_track_ok(doc):
    """A run reset estops every car, the observer too (its guard latches estop for latch_s) while it stands still: a
    confirmed track on drive_arc stays ok through the latch."""
    seg = fx.segment(doc, "drive_arc")
    ts = [s["tick_wall"] for s in seg["scans"]]
    t0 = ts[len(ts) // 2]
    rows = run(doc, seg, guard=lambda t: "estop" if t0 <= t < t0 + 1.0 else "idle", confirmed=True)
    _never_while_not_ok(rows)
    window = [r for r in rows if r[0] == "scan" and t0 - 0.5 <= r[1] <= t0 + 1.5]
    assert window and all(r[4][1] != "observer_moving" for r in window), {r[4] for r in window}
    assert sum(r[4][0] for r in window) > 0.8 * len(window)


def test_bad_a_hidden_car_coasts_then_goes_lost_and_stays_not_ok(doc):
    """drive_behind_crate past its recorded clock step, confirmed: the car drives behind crate_1; the track coasts (ok
    while its sigma holds), then the sigma bound or the coast limit makes it not ok, lost and unconfirmed by the
    coast limit, and it never comes back ok by itself (the drive goes on behind the crate)."""
    seg = fx.segment(doc, "drive_behind_crate")
    rows = run(doc, seg, confirmed=True, after=AFTER_CLOCK_STEP)
    _never_while_not_ok(rows)
    assert rows[0][4] == (True, None) and rows[0][3] is not None, rows[0][4]
    last_seen = max(r[1] for r in rows if r[0] == "scan" and r[3] is not None)
    coasting = [r for r in rows if r[1] > last_seen]
    first_bad = next(r for r in coasting if not r[4][0])
    assert first_bad[4][1] in ("sigma", "lost"), first_bad[4]
    assert first_bad[1] - last_seen <= params().track.coast_s + 1e-6
    lost = next(r for r in coasting if r[4] == (False, "lost"))
    assert params().track.coast_s < lost[1] - last_seen < params().track.coast_s + 0.2, lost[1] - last_seen
    i = rows.index(first_bad)
    assert all(not r[4][0] for r in rows[i:]), "a lost track came back ok without a confirmation"
    assert all(not r[2].track.confirmed for r in rows if r[1] >= lost[1])


def test_bad_a_scan_without_the_car_publishes_no_pose(doc):
    """A static scene with the car hidden behind the crate: even a confirmed, fresh track publishes no pose for a
    scan without a measurement (a pose is a measurement update)."""
    seg = fx.segment(doc, "hidden_behind_crate")
    rows = run(doc, seg, confirmed=True)
    assert all(r[3] is None for r in rows if r[0] == "scan")


# ------------------------------------------------------------------ the good path


def _last_move(seg):
    return max(c["arrival"] for c in seg["cmd"] if abs(c["v"]) > 1e-6 or abs(c["w"]) > 1e-6)


def test_bad_a_scan_gap_loses_the_track_and_its_episode(doc):
    """drive_corridor_east holds a recorded 1.9 s wall-clock step (a gap of scans and commands) at 2.5 s: the track is lost and
    re-acquires, and the episode that spanned the loss is dropped with its samples from before the move. The rest
    of the drive is no episode from rest, so it never confirms: not ok to the end."""
    seg = fx.segment(doc, "drive_corridor_east")
    rows = run(doc, seg)
    _never_while_not_ok(rows)
    lost = next(i for i, r in enumerate(rows) if r[2].track.lost)
    assert 2.0 < rows[lost][1] - seg["scans"][0]["tick_wall"] < 5.0
    assert any(not r[2].track.lost and r[2].last_obs is not None and r[2].last_obs.z is not None
               for r in rows[lost:]), "it never re-acquired"
    assert not any(r[4][0] for r in rows), "an episode spanning the loss confirmed"
    res = rows[-1][2].last_confirm
    assert res is not None and not res.passed and res.reason == "no measurements before the move", res


def test_a_drive_confirms_at_its_end_then_tracks(doc):
    """drive_arc from the operator's (truth) pose: unconfirmed during the drive (one 8 s episode), the episode
    passes after the car stops, then the localizer is ok and its poses sit on truth."""
    seg = fx.segment(doc, "drive_arc")
    rows = run(doc, seg)
    _never_while_not_ok(rows)
    oks = [i for i, r in enumerate(rows) if r[4][0]]
    assert oks, {r[4] for r in rows}
    assert rows[oks[0]][1] > _last_move(seg)
    first_scan = next(i for i, r in enumerate(rows) if r[0] == "scan")
    reasons_before = {r[4][1] for r in rows[first_scan:oks[0]]}
    assert reasons_before <= {"unconfirmed", "sigma"}, reasons_before
    passed = rows[oks[0]][2].last_confirm
    assert passed is not None and passed.passed and 0.5 <= passed.ratio <= 1.5, passed
    poses = [r[3] for r in rows if r[3] is not None]
    assert poses
    errs = [math.hypot(x - tx, y - ty) for (t, x, y, yaw) in poses
            for tx, ty, _ in [fx.truth_at(seg, t, doc["tracked"])]]
    assert np.median(errs) < 0.03 and max(errs) < 0.06, (np.median(errs), max(errs))


def test_a_confirmed_drive_publishes_poses_tf_and_forwards_while_ok(doc):
    seg = fx.segment(doc, "drive_arc")
    rows = run(doc, seg, confirmed=True)
    _never_while_not_ok(rows)
    scans = [r for r in rows if r[0] == "scan"]
    assert sum(r[4][0] for r in scans) > 0.9 * len(scans)
    errs, yaw_errs = [], []
    for kind, t, s, pose, (ok, _), tf, fwd in rows:
        if ok:
            assert tf is not None and fwd is True
            tx, ty, tyaw = fx.truth_at(seg, t, doc["tracked"])
            errs.append(math.hypot(tf[0] - tx, tf[1] - ty))
            yaw_errs.append(abs(tc.wrap(tf[2] - tyaw)))
    assert np.percentile(errs, 95) < 0.06 and np.median(yaw_errs) < 0.15, (np.percentile(errs, 95),
                                                                           np.median(yaw_errs))


def test_a_pose_carries_the_scan_time(doc):
    seg = fx.segment(doc, "drive_arc")
    rows = run(doc, seg, confirmed=True)
    assert all(r[3][0] == r[1] for r in rows if r[3] is not None)


def test_a_stale_command_predicts_zero():
    s = lc.start(params(), fx.static_map(), (1.0, 1.0, 0.0), EPOCH, 0.0)
    s = lc.on_cmd(s, 0.2, 0.0, 0.0)
    moved = lc._predict(s, 0.2).x[tc.IX] - 1.0
    stale = lc._predict(s, 2.0).x[tc.IX] - lc._predict(s, 0.25).x[tc.IX]
    assert moved > 0.005 and abs(stale) < 0.02, (moved, stale)


# ------------------------------------------------------------------ documents


def test_the_localization_doc_is_the_pose_publishers_shape(doc):
    s = lc.start(params(), fx.static_map(), (1.0, 1.0, 0.0), EPOCH, 0.0)
    d = lc.localization_doc(s, 0.5)
    assert tuple(d) == lc.STATE_KEYS and d == {"ok": False, "epoch": EPOCH, "age_s": None}
    seg = fx.segment(doc, "drive_arc")
    rows = run(doc, seg, confirmed=True)
    kind, t, s, *_ = rows[-1]
    d = lc.localization_doc(s, t + 0.05)
    assert d["ok"] is True and d["epoch"] == EPOCH and 0.0 <= d["age_s"] <= 0.3


def test_the_track_state_never_carries_a_pose(doc):
    seg = fx.segment(doc, "drive_corridor_east")
    rows = run(doc, seg)
    kind, t, s, *_ = rows[5]
    d = lc.track_state_doc(s, t)
    assert d["ok"] is False and d["reason"] == "unconfirmed" and d["confirmed"] is False
    flat = lc.text(d)
    assert not any(k in d for k in ("x", "y", "yaw", "pose")) and "pose" not in flat
    assert set(d) >= {"strip_free", "epoch", "sigma_xy_m", "updates", "age_s", "candidates", "confirm", "lost"}


def test_strip_free_in_the_track_state():
    smap = fx.static_map()
    open_ = lc.start(params(), smap, (1.5, 0.55, 0.0), EPOCH, 0.0)
    wall = lc.start(params(), smap, (3.75, 0.55, 0.0), EPOCH, 0.0)  # 0.25 m from the east wall, facing it
    assert lc.track_state_doc(open_, 0.0)["strip_free"] is True
    assert lc.track_state_doc(wall, 0.0)["strip_free"] is False


def test_the_lease_doc():
    s = lc.start(params(), fx.static_map(), (1.0, 1.0, 0.0), EPOCH, 0.0)
    assert lc.lease_doc(s, 1234.5678) == {"tracked": "tracked", "epoch": EPOCH, "since": 1234.568}
    assert tuple(lc.lease_doc(s, 0.0)) == lc.LEASE_KEYS


# ------------------------------------------------------------------ maps


def test_the_nav_grid_clears_the_tracked_car_and_adds_the_observer():
    grid = fx.rasterize()  # the tracked car at its initial pose is in it, the observer is not
    observer = (2.6, 1.6, math.pi / 2)
    out = lc.nav_grid(grid, fx.GRIPPER, fx.INITIAL, 0.10, tc.Box(0.26, 0.22), observer)
    occ = lambda g, x, y: g.data[g.cells(np.array([[x, y]]))[0][0], g.cells(np.array([[x, y]]))[1][0]]
    assert occ(grid, *fx.INITIAL[:2]) == 100 and occ(out, *fx.INITIAL[:2]) == 0
    assert occ(grid, *observer[:2]) == 0 and occ(out, *observer[:2]) == 100
    assert occ(out, 2.6, 2.05) == 100  # crate_1 stays
    assert grid.data is not out.data and occ(grid, *fx.INITIAL[:2]) == 100  # the input is unchanged


def test_the_pgm_is_map_savers():
    data = np.array([[0, 100], [-1, 50]], dtype=np.int16)  # row 0 = lowest y
    grid = tc.Grid(data, 0.05, -1.0, -2.0)
    raw = lc.pgm_bytes(grid)
    header, pixels = raw[:len(b"P5\n2 2\n255\n")], raw[len(b"P5\n2 2\n255\n"):]
    assert header == b"P5\n2 2\n255\n"
    assert list(pixels) == [lc.PGM_UNKNOWN, lc.PGM_UNKNOWN, lc.PGM_FREE, lc.PGM_OCCUPIED]  # top row first
    y = lc.map_yaml(grid, "map.pgm")
    assert y["origin"] == [-1.0, -2.0, 0.0] and y["mode"] == "trinary" and y["resolution"] == 0.05


def test_a_rotated_map_is_refused():
    with pytest.raises(ValueError):
        lc.grid_of(2, 1, 0.05, 0.0, 0.0, 0.3, [0, 0])
    g = lc.grid_of(2, 1, 0.05, 0.5, 0.25, 0.0, [0, 100])
    assert g.data.tolist() == [[0, 100]] and g.origin_x == 0.5


# ------------------------------------------------------------------ params


def _doc(**changes):
    d = {"schema": lc.SCHEMA, "tracked": {"id": "t"}, "observer": {"id": "o"},
         "tracked_box": {"length_m": 0.26, "width_m": 0.22}, "observer_box": {"length_m": 0.26, "width_m": 0.22},
         "boundary": {"x_min": 0.0, "y_min": 0.0, "x_max": 4.0, "y_max": 3.0},
         "tracking": {"scan_rate_hz": 7.2, "coast_scans": 5, "noise_sigma_m": 0.015, "sigma_max_m": 0.08,
                      "confirm_v_mps": 0.25, "confirm_s": 0.3, "clearance_m": 0.10, "clear_margin_m": 0.10,
                      "fresh_s": 1.0}}
    for path, value in changes.items():
        node = d
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        if value is KeyError:
            del node[keys[-1]]
        else:
            node[keys[-1]] = value
    return d


@pytest.mark.parametrize("path, value", [
    ("schema", "hive.track-params.v0"), ("tracked_box.length_m", None), ("tracked_box.width_m", 0),
    ("tracking.coast_scans", 0), ("tracking.coast_scans", True), ("tracking.coast_scans", 2.5),
    ("tracking.noise_sigma_m", KeyError), ("tracking.sigma_max_m", -0.1), ("boundary.x_max", -1.0),
    ("tracking.scan_rate_hz", float("nan")), ("observer_box", KeyError),
])
def test_bad_params_are_refused(path, value):
    with pytest.raises(lc.LocalizerParamsError):
        lc.params_from_dict(_doc(**{path: value}))


def test_params_from_a_document():
    p = lc.params_from_dict(_doc())
    assert p.track.box == tc.Box(0.26, 0.22) and math.isclose(p.track.coast_s, 5 / 7.2)
    assert math.isclose(p.strip_m, 1.5 * 0.25 * 0.3) and p.track.cluster.noise_sigma_m == 0.015
    assert p.boundary == (0.0, 0.0, 4.0, 3.0) and p.fresh_s == 1.0 and p.tracked_id == "t"


# ------------------------------------------------------------------ the rule holds without the caller's tick


def test_bad_an_unticked_state_is_judged_at_now(doc):
    """The shell's timer may be late: judge, tf_pose, forward_nav and the localization doc coast the track to their
    own time, so an ok state read 2 s later without a tick is lost, not ok."""
    seg = fx.segment(doc, "drive_arc")
    rows = run(doc, seg, confirmed=True)
    kind, t, s, pose, (ok, _), tf, fwd = next(r for r in reversed(rows) if r[4][0] and r[3] is not None)
    assert ok and lc.forward_nav(s, t) is True
    later = t + 2.0
    s = lc.on_observer_guard(lc.on_observer_localization(s, True, EPOCH, later), "idle", later)
    assert lc.judge(s, later) == (False, "lost")
    assert lc.tf_pose(s, later) is None and lc.forward_nav(s, later) is False
    assert lc.localization_doc(s, later)["ok"] is False
    assert lc.track_state_doc(s, later)["confirmed"] is False


@pytest.mark.parametrize("flag", ["lost", "ambiguous"])
def test_bad_a_passed_episode_does_not_confirm_a_lost_or_ambiguous_track(flag):
    s = lc.start(params(), fx.static_map(), (1.0, 1.0, 0.0), EPOCH, 0.0)
    track = dataclasses.replace(s.track, **{flag: True})
    passed = tc.ConfirmResult(True, 1.0, 0.0, 0.1, 0.1, "passed")
    out, confirm, result = lc._confirmed(s, track, dataclasses.replace(s.confirm, result=passed))
    assert out.confirmed is False and result is passed and confirm.result is None
    out, _, _ = lc._confirmed(s, s.track, dataclasses.replace(s.confirm, result=passed))
    assert out.confirmed is True
