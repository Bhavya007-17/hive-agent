"""Tests for hive_car_stack.track_core (phase A10, docs/TRACKING.md), on recorded emulator scans with truth.

The recording (test/data/track_rec_laptop.json.gz, scripts/track_record.py) holds lidar_01's scans from its work_area
parking pose with the emulator's truth of every car: static scenes (the gripper car at 1 to 2.4 m, hidden behind
crate_1, a decoy car beside and ahead of it) and four drives through the gripper car's cmd guard. Emulated
evidence: test-only, no node reads it.

Falsification first (self-check a): a map-static point is never kept, a car-sized cluster is never rejected, an
ambiguity is always flagged. scripts/a10_mutants.sh shows each of these tests failing on a mutant of the core.
"""
import dataclasses
import math

import numpy as np
import pytest

import track_fixture as fx
from hive_car_stack import track_core as tc


@pytest.fixture(scope="module")
def doc():
    return fx.load_recording()


@pytest.fixture(scope="module")
def smap():
    return fx.static_map()


def _static_scenes(doc):
    return [s for s in doc["segments"] if s["kind"] == "static"]


def _visible_scenes(doc):
    return [s for s in _static_scenes(doc) if not s["name"].startswith(("hidden", "decoy"))]


def _dynamic(seg, scan, doc, smap):
    sp = fx.points_of(seg, scan, doc["observer"])
    return sp, sp.subset(smap.dynamic(sp.xy))


# ------------------------------------------------------------------------------------- bad cases first (item a)


def test_bad_map_static_point_is_never_kept_synthetic(smap):
    crate = (2.6, 2.05)  # arena obstacle crate_1, 0.30 x 0.20
    on_crate = [crate[0], crate[1]]
    near_face = [crate[0], crate[1] - 0.10 - 0.06]  # 6 cm off the south face: inside the 0.10 m clearance
    on_wall = [2.0, 0.0]
    outside = [4.2, 1.0]
    near_boundary = [3.95, 1.0]  # inside the arena but within the clearance of its boundary
    pts = np.array([on_crate, near_face, on_wall, outside, near_boundary])
    assert smap.static(pts).all(), smap.static(pts)
    free = np.array([[2.0, 1.2], [3.0, 1.2]])
    assert not smap.static(free).any()


def test_bad_point_outside_the_arena_is_static_without_walls():
    """A SLAM map sees past the arena (an open side, a person standing outside): free cells beyond the boundary
    hold no wall to subtract, so the arena boundary alone must drop those points."""
    grid = tc.Grid(np.zeros((80, 100), dtype=np.int16), 0.05, -0.5, -0.5)  # free from -0.5 to 4.5 / 3.5, no walls
    smap = tc.StaticMap.build(grid, (0.0, 0.0, 4.0, 3.0), 0.10, fx.GRIPPER, (0.55, 0.55, 0.0), 0.10)
    beyond = np.array([[4.3, 1.0], [2.0, -0.3], [-0.3, 2.0], [2.0, 3.3]])
    inside_clearance = np.array([[3.95, 1.0], [2.0, 0.05]])
    assert smap.static(beyond).all(), smap.static(beyond)
    assert smap.static(inside_clearance).all(), smap.static(inside_clearance)
    assert not smap.static(np.array([[2.0, 1.5]])).any()


def test_bad_map_static_point_is_never_kept_recorded(doc, smap):
    """Every return of every recorded static scene that the core keeps lies on a car (truth): the walls, divider,
    crate, post and block never survive the subtraction."""
    kept_off_car = []
    for seg in _static_scenes(doc):
        for scan in seg["scans"]:
            _, dyn = _dynamic(seg, scan, doc, smap)
            on_car = np.zeros(len(dyn.xy), dtype=bool)
            for car in (doc["tracked"], doc["decoy"]):
                x, y, yaw = fx.truth_at(seg, scan["tick_wall"], car)
                on_car |= fx.GRIPPER.contains(dyn.xy, x, y, yaw, margin=0.05)
            kept_off_car += [(seg["name"], p.round(2).tolist()) for p in dyn.xy[~on_car]]
    assert kept_off_car == []


def test_bad_hidden_car_leaves_nothing_to_track(doc, smap):
    seg = fx.segment(doc, "hidden_behind_crate")
    for scan in seg["scans"]:
        _, dyn = _dynamic(seg, scan, doc, smap)
        assert len(dyn.xy) == 0


def test_bad_initial_footprint_is_cleared(doc, smap):
    """The map holds the tracked car where it stood while the observer mapped (its initial pose): its own returns
    there must survive, or the track starts blind."""
    seg = fx.segment(doc, "dropoff_2m")  # the gripper car exactly at its initial pose
    for scan in seg["scans"]:
        _, dyn = _dynamic(seg, scan, doc, smap)
        assert len(dyn.xy) >= 4


def test_bad_car_sized_cluster_is_never_rejected(doc, smap):
    """The gripper car at 1 to 2.4 m, every yaw recorded: its clusters (one, or fragments where empty bins split a
    face at range) are car sized, their union is car sized, and observe takes it as the one candidate."""
    p = fx.params()
    for seg in _visible_scenes(doc):
        for scan in seg["scans"]:
            sp, dyn = _dynamic(seg, scan, doc, smap)
            t = scan["tick_wall"]
            x, y, yaw = fx.truth_at(seg, t, doc["tracked"])
            groups = tc.clusters(dyn.xy, dyn.ranges, sp.angle_increment, p.cluster)
            on_car = [g for g in groups if fx.GRIPPER.contains(dyn.xy[g], x, y, yaw, margin=0.05).all()]
            assert on_car, seg["name"]
            assert all(tc.size_class(dyn.xy[g], fx.GRIPPER, p.cluster) != "oversize" for g in on_car)
            union = np.concatenate(on_car)
            assert tc.size_class(dyn.xy[union], fx.GRIPPER, p.cluster) == "car", (seg["name"], len(union))
            state = tc.initial_state((x, y, yaw), t, sigma_xy=0.10)
            _, ob = tc.observe(state, sp, smap, p, t)
            assert ob.candidates == 1 and not ob.ambiguous and ob.z is not None, (seg["name"], ob)
            assert ob.points >= len(union) - 1, (seg["name"], ob.points, len(union))


def test_bad_car_sized_cluster_is_never_rejected_synthetic():
    p = fx.params()
    box = fx.GRIPPER
    for yaw in np.linspace(0.0, math.pi, 9):
        corners = box.corners(1.0, 1.0, yaw)
        # two faces at 1 cm spacing: the largest diameter is the diagonal
        faces = np.concatenate([np.linspace(corners[0], corners[1], 27), np.linspace(corners[1], corners[2], 23)])
        assert tc.size_class(faces, box, p.cluster) == "car", yaw
    wall = np.stack([np.linspace(0.0, 0.6, 30), np.zeros(30)], axis=1)
    assert tc.size_class(wall, box, p.cluster) == "oversize"
    assert tc.size_class(np.array([[1.0, 1.0]]), box, p.cluster) == "small"


def test_bad_ambiguity_is_always_flagged_decoy_beside(doc, smap):
    """camera_01 parked 30 cm beside the gripper car (8 cm gap): every scan is ambiguous (an oversize cluster, or
    two car-sized candidates in the gate), the state keeps its position, and the ok rule says ambiguous."""
    seg = fx.segment(doc, "decoy_beside")
    p = fx.params()
    for scan in seg["scans"]:
        t = scan["tick_wall"]
        truth = fx.truth_at(seg, t, doc["tracked"])
        state = dataclasses.replace(tc.initial_state(truth, t, sigma_xy=0.10), confirmed=True)
        new, ob = tc.observe(state, fx.points_of(seg, scan, doc["observer"]), smap, p, t)
        assert ob.ambiguous and new.ambiguous, ob
        assert ob.z is None
        np.testing.assert_array_equal(new.x, state.x)
        assert not new.confirmed
        ok, reason = tc.ok_rule(_good_observer(), 3, new, 1.0, p)
        assert (ok, reason) == (False, "ambiguous")


def test_bad_ambiguity_is_always_flagged_synthetic(smap):
    """Two car-sized clusters inside the gate (built from scratch, no recording): ambiguous, no update."""
    p = fx.params()
    origin = (2.6, 1.6)
    box = fx.GRIPPER

    def face_points(cx, cy):
        corners = box.corners(cx, cy, 0.0)
        return np.linspace(corners[0], corners[1], 12)  # the north face, seen from the observer

    pts = np.concatenate([face_points(1.6, 1.0), face_points(1.6 + 0.40, 1.0)])  # clear of post_1's keep-out
    scan = _synthetic_scan(origin, pts)
    assert smap.dynamic(scan.xy).all()
    state = tc.initial_state((1.8, 1.0, 0.0), 0.0, sigma_xy=0.20)
    new, ob = tc.observe(state, scan, smap, p, 0.0)
    assert ob.candidates == 2 and ob.ambiguous, ob
    np.testing.assert_array_equal(new.x, state.x)


def _synthetic_scan(origin, pts, beams=360):
    """A ScanPoints whose returns are pts (each in its own beam) from origin."""
    inc = 2 * math.pi / beams
    rel = np.asarray(pts) - np.asarray(origin)
    theta = np.arctan2(rel[:, 1], rel[:, 0])
    idx = np.round((theta + math.pi) / inc).astype(int) % beams
    ranges = np.full(beams, np.inf)
    ranges[idx] = np.linalg.norm(rel, axis=1)
    return tc.scan_points(ranges, -math.pi, inc, 0.05, 12.0, (origin[0], origin[1], 0.0))


def _raycast_bodies(origin, bodies, rng, beams=360):
    """A scan from origin of boxes [(box, (x, y, yaw))] inside the arena's boundary walls, range noise NOISE_SIGMA
    from rng."""
    inc = 2 * math.pi / beams
    theta = -math.pi + np.arange(beams) * inc
    dirs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    x0, y0, x1, y1 = fx.boundary()
    with np.errstate(divide="ignore", invalid="ignore"):
        walls = [(lim - origin[k]) / dirs[:, k] for k, lim in ((0, x0), (0, x1), (1, y0), (1, y1))]
    ranges = np.min([np.where(w > 0, w, np.inf) for w in walls], axis=0)
    for box, pose in bodies:
        ranges = np.minimum(ranges, tc.ray_boxes(origin, dirs, box, [pose[:2]], pose[2])[0])
    ranges = ranges + rng.normal(0.0, fx.NOISE_SIGMA, beams)
    return tc.scan_points(ranges, -math.pi, inc, 0.05, 12.0, (origin[0], origin[1], 0.0))


# A11 self-check c, place_object's back-off (runs/selfcheck/a11, run 1): lidar_01 at (2.375, 1.5625), the gripper
# car backing away from a 5 cm block it released; the block's own cluster fitted to the car behind it
A11_LIDAR = (2.375, 1.5625)
A11_YAW = 2.7878
A11_BLOCK = (3.2055, 1.9374, 0.0)
BLOCK_5CM = tc.Box(0.05, 0.05)


def _backing_car(back_m, jaw_m=0.17):
    c, s = math.cos(A11_YAW), math.sin(A11_YAW)
    return A11_BLOCK[0] - (jaw_m + back_m) * c, A11_BLOCK[1] - (jaw_m + back_m) * s, A11_YAW


def test_bad_block_beside_the_car_is_never_a_second_candidate(smap):
    """A released block beside the car: first linked into the car's cluster (oversize: split into the returns on
    the fitted box and the block, which is no body), then its own car-sized cluster (2 points or more, small) whose
    fit_centre lands on the car itself: the car's returns explain the window and the block's own returns are off
    the fitted box. It is no candidate, so the car stays the one update all through the back-off. Before the
    support rule this was `ambiguous` at 0.05 m (oversize) and from 0.10 m on (two candidates, their union not car
    sized), and the place's pose check failed."""
    p = fx.params()
    rng = np.random.default_rng(7)
    duplicates = linked = 0
    for back in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        car = _backing_car(back)
        scan = _raycast_bodies(A11_LIDAR, [(fx.GRIPPER, car), (BLOCK_5CM, A11_BLOCK)], rng)
        state = dataclasses.replace(tc.initial_state(car, 0.0, sigma_xy=0.03), confirmed=True)
        new, ob = tc.observe(state, scan, smap, p, 0.0)
        assert not ob.ambiguous and ob.candidates == 1, (back, ob)
        assert math.hypot(ob.z[0] - car[0], ob.z[1] - car[1]) < 0.03, (back, ob.z)
        assert new.confirmed
        dyn = scan.subset(smap.dynamic(scan.xy))
        for g in tc.clusters(dyn.xy, dyn.ranges, scan.angle_increment, p.cluster):
            on_block = BLOCK_5CM.contains(dyn.xy[g], A11_BLOCK[0], A11_BLOCK[1], 0.0, margin=0.03)
            if on_block.any() and not on_block.all() and tc.size_class(dyn.xy[g], fx.GRIPPER, p.cluster) == \
                    "oversize":
                linked += 1  # the block still linked to the car's cluster: oversize, split by its fit
            if not on_block.all():
                continue
            fit = tc.fit_centre(scan, dyn.beam[g], fx.GRIPPER, A11_YAW, p)
            rz = fit.cov + np.eye(2) * tc.meas_sigma(p, 1.0) ** 2
            if tc.size_class(dyn.xy[g], fx.GRIPPER, p.cluster) == "car" and tc.mahalanobis2(state, fit.centre, rz) \
                    <= p.gate_chi2:
                duplicates += 1  # the block alone: sized as a car and its fit in the gate
                assert fit.support < p.min_support, (back, fit.support)
    assert duplicates >= 3 and linked >= 1, (duplicates, linked)  # both cases exercised, not missed


# A11 gate run 4, L3 (runs/selfcheck/a11/20261129T151603): lidar_01 parked at (2.3843, 1.462), the gripper car
# backing south (0.13 m of a commanded 0.25 m) from red_block_1, released straight ahead of it at (3.326, 1.908)
A11_L3_LIDAR = (2.3843, 1.462)
A11_L3_BLOCK = (3.326, 1.908, 0.0)
A11_L3_FROM, A11_L3_TO = (3.320, 1.745, 1.483), (3.310, 1.613, 1.503)


def test_bad_block_ahead_of_the_backing_car_is_never_a_second_body(smap):
    """A released block straight ahead of the backing car, seen apart from it: its own cluster (4 returns, 6 cm)
    is car sized and its box fit, about 0.14 m off the car and inside the gate, holds those returns (support 0.75
    to 1), so the support rule alone took it for a second body. It is crowded by the car: it spans less, the
    car's fit is nearest the prediction, and every box that holds the block's returns and fits nearly as well as
    its best overlaps every such box of the car's by more than crowd_overlap_m, so no second car fits there. The
    car stays the one update all through the back-off. Before that rule 16 of these 220 scans were ambiguous, and
    run 4's L3 ended uncertain on the unconfirmed track."""
    p = fx.params()
    small_bodies = 0
    for k in range(11):
        car = tuple(a + k / 10 * (b - a) for a, b in zip(A11_L3_FROM, A11_L3_TO))
        for seed in range(20):
            rng = np.random.default_rng(seed)
            scan = _raycast_bodies(A11_L3_LIDAR, [(fx.GRIPPER, car), (BLOCK_5CM, A11_L3_BLOCK)], rng)
            state = dataclasses.replace(tc.initial_state(car, 0.0, sigma_xy=0.03), confirmed=True)
            new, ob = tc.observe(state, scan, smap, p, 0.0)
            assert not ob.ambiguous and ob.candidates == 1, (k, seed, ob)
            assert math.hypot(ob.z[0] - car[0], ob.z[1] - car[1]) < 0.03, (k, seed, ob.z)
            assert new.confirmed
            dyn = scan.subset(smap.dynamic(scan.xy))
            for g in tc.clusters(dyn.xy, dyn.ranges, scan.angle_increment, p.cluster):
                if not BLOCK_5CM.contains(dyn.xy[g], A11_L3_BLOCK[0], A11_L3_BLOCK[1], 0.0, margin=0.03).all():
                    continue
                fit = tc.fit_centre(scan, dyn.beam[g], fx.GRIPPER, car[2], p)
                rz = fit.cov + np.eye(2) * tc.meas_sigma(p, 1.0) ** 2
                if tc.size_class(dyn.xy[g], fx.GRIPPER, p.cluster) == "car" and fit.support >= p.min_support and \
                        tc.mahalanobis2(state, fit.centre, rz) <= p.gate_chi2:
                    small_bodies += 1  # the block alone holds its own fit in the gate: the case exercised
    assert small_bodies >= 10, small_bodies


# A11 gate run 5, L1 (runs/selfcheck/a11/20261129T190441): lidar_01 parked at (2.4684, 1.5552), the gripper car
# backing from red_block_1, released 0.17 m straight ahead of it at (3.3224, 2.0978), to (3.2629, 1.8101)
A11_L1_LIDAR = (2.4684, 1.5552)
A11_L1_BLOCK = (3.3224, 2.0978, 0.1019)
A11_L1_FROM, A11_L1_TO = (3.3053, 1.9287, 1.47), (3.2629, 1.8101, 1.460)


@pytest.mark.parametrize("sigma, ahead", [(0.05, 0.0), (0.08, 0.0), (0.05, 0.03)])
def test_bad_block_ahead_in_a_wide_gate_is_crowded(smap, sigma, ahead):
    """Run 5's L1 back-off in the gate the live track had (sigma 0.05 to 0.08, the prediction up to 0.03 m ahead
    of the car): the block's boxes that hold its returns overlap the car, but the farthest of them clears the car's
    fitted centre by 0.051 to 0.064 m, past the room (0.05 m) of the room rule, which left 34 to 51 of 110 such
    scans ambiguous, and run 5's L1 ended uncertain. Every plausible box of the block's overlaps every plausible
    box of the car's by more than crowd_overlap_m (no car fits beside it), so it is crowded: the car stays the
    update."""
    p = fx.params()
    ambiguous = []
    for k in range(11):
        car = tuple(a + k / 10 * (b - a) for a, b in zip(A11_L1_FROM, A11_L1_TO))
        predicted = (car[0] + ahead * math.cos(car[2]), car[1] + ahead * math.sin(car[2]), car[2])
        for seed in range(3):
            scan = _raycast_bodies(A11_L1_LIDAR, [(fx.GRIPPER, car), (BLOCK_5CM, A11_L1_BLOCK)],
                                   np.random.default_rng(seed))
            state = dataclasses.replace(tc.initial_state(predicted, 0.0, sigma_xy=sigma), confirmed=True)
            new, ob = tc.observe(state, scan, smap, p, 0.0)
            if ob.ambiguous:
                ambiguous.append((k, seed, ob.candidates))
                continue
            assert ob.candidates == 1 and math.hypot(ob.z[0] - car[0], ob.z[1] - car[1]) < 0.03, (k, seed, ob)
    assert len(ambiguous) <= 1, ambiguous


@pytest.mark.parametrize("sigma, dyaw", [(0.06, 0.0), (0.06, -0.08), (0.08, -0.08)])
def test_bad_block_ahead_that_beams_see_through_is_crowded(smap, sigma, dyaw):
    """Gated run 12's L3 end (the place's back-off 0.294 m behind the released block) in the gate the live track
    had once a scan went ambiguous (sigma 0.045 to 0.08, its heading up to 0.08 rad off), seen by the emulator's own
    lidar model (fx.load_a11_run12_l3: _raycast_bodies never shows it). The block's 3 returns are car sized, in the
    gate, and hold their box fit, but every box that holds them and fits nearly as well as its best has two or more
    beams returning from beyond it (the wall seen through the box): no car is there. Weighing those boxes, the
    crowded rule found the block's farthest clear of the car's (overlap -0.003 to 0.019 m), so 17 to 22 of these 60
    scans were ambiguous, the track never re-confirmed, and the place ended uncertain. A box that beams see through
    is no place a car may be: the block is crowded and the car stays the one update."""
    doc, p = fx.load_a11_run12_l3(), fx.params()
    car = tuple(doc["car"])
    state = dataclasses.replace(tc.initial_state((car[0], car[1], car[2] + dyaw), 0.0, sigma_xy=sigma),
                                confirmed=False)
    block_bodies = 0
    for ranges in doc["scans"]:
        scan = tc.scan_points([r if r >= 0 else math.inf for r in ranges], doc["angle_min"], doc["angle_increment"],
                              doc["range_min"], doc["range_max"], tuple(doc["laser_tf"]))
        new, ob = tc.observe(state, scan, smap, p, 0.0)
        assert not ob.ambiguous and ob.candidates == 1, ob
        assert math.hypot(ob.z[0] - car[0], ob.z[1] - car[1]) < 0.03, ob.z
        dyn = scan.subset(smap.dynamic(scan.xy))
        for g in tc.clusters(dyn.xy, dyn.ranges, scan.angle_increment, p.cluster):
            if not BLOCK_5CM.contains(dyn.xy[g], doc["block"][0], doc["block"][1], doc["block"][2], margin=0.03).all():
                continue
            fit = tc.fit_centre(scan, dyn.beam[g], fx.GRIPPER, state.x[tc.IYAW], p)
            rz = fit.cov + np.eye(2) * tc.meas_sigma(p, 1.0) ** 2
            if tc.size_class(dyn.xy[g], fx.GRIPPER, p.cluster) == "car" and fit.support >= p.min_support and \
                    tc.mahalanobis2(state, fit.centre, rz) <= p.gate_chi2:
                block_bodies += 1  # the block alone a body in the gate: the case exercised
    assert block_bodies >= 15, block_bodies


# Two cars 90 degrees apart (the A11 crowded sweeps, DECISIONS.md): from lidar_01 the tracked car, west of the
# other, is mostly hidden behind it
TWO_CARS_LIDAR = (2.0 + 0.8 * math.cos(math.radians(30.0)), 1.9)
TWO_CARS_OTHER = (2.0, 1.5, 0.0)


@pytest.mark.parametrize("gap, sigma, weak_overlap", [(0.02, 0.08, -0.02), (0.05, 0.10, -0.04)])
def test_bad_crowded_body_leaves_room_for_the_fit_error(smap, gap, sigma, weak_overlap):
    """The crowded rule falsified at its overlap: the tracked car turned 90 degrees, gap m west of a second car
    that hides most of it, both in a wide gate. The tracked car's cluster takes in some of the second car's
    returns (so it spans more) and its best box lands 0.10 to 0.15 m off its centre, overlapping the second
    car's plausible boxes by 0.04 to 0.06 m; its plausible boxes that come nearest its true place clear them by
    0.015 to 0.026 m. A rule that calls a body crowded when the boxes merely come near (crowd_overlap_m -0.02 or
    -0.04) takes the second car, which spans less, for crowded, and the update lands that far off the car. So
    does one that weighs only the tracked car's best box (runs/scratch/a11/s136-s137). With the default both stay
    bodies: ambiguous."""
    p = fx.params()
    tracked = (TWO_CARS_OTHER[0] - (0.242 + gap), TWO_CARS_OTHER[1], math.pi / 2)
    scan = _raycast_bodies(TWO_CARS_LIDAR, [(fx.GRIPPER, TWO_CARS_OTHER), (fx.GRIPPER, tracked)],
                           np.random.default_rng(1))
    state = dataclasses.replace(tc.initial_state(tracked, 0.0, sigma_xy=sigma), confirmed=True)
    new, ob = tc.observe(state, scan, smap, p, 0.0)
    assert ob.ambiguous and ob.candidates == 2 and ob.z is None, ob
    assert not new.confirmed
    _, weak = tc.observe(state, scan, smap, dataclasses.replace(p, crowd_overlap_m=weak_overlap), 0.0)
    assert not weak.ambiguous and math.hypot(weak.z[0] - tracked[0], weak.z[1] - tracked[1]) > 0.08, weak


def test_bad_small_body_with_room_beside_the_other_is_still_ambiguous(smap):
    """A small body is crowded only when no box holding its returns clears the bigger one's fitted centre: a
    tracked car seen only as a 6 cm fragment (the rest hidden) beside a second car 0.30 m away stays two bodies,
    ambiguous, never the second car."""
    p = fx.params()
    origin = (2.6, 1.6)
    tracked, other = (1.8, 1.0), (1.8 + 0.30, 1.0)
    corners = fx.GRIPPER.corners(tracked[0], tracked[1], 0.0)
    west = np.linspace(corners[0], corners[1], 12)
    west = west[np.argsort(west[:, 0])][:3]  # the tracked car's north face, its west end only
    oc = fx.GRIPPER.corners(other[0], other[1], 0.0)
    pts = np.concatenate([west, np.linspace(oc[0], oc[1], 12)])
    scan = _synthetic_scan(origin, pts)
    assert smap.dynamic(scan.xy).all()
    dyn = scan.subset(smap.dynamic(scan.xy))
    groups = tc.clusters(dyn.xy, dyn.ranges, scan.angle_increment, p.cluster)
    assert len(groups) == 2
    small, big = sorted(groups, key=lambda g: tc.diameter(dyn.xy[g]))
    assert tc.diameter(dyn.xy[small]) < tc.diameter(dyn.xy[big]) and \
        tc.fit_centre(scan, dyn.beam[small], fx.GRIPPER, 0.0, p).support >= p.min_support  # a small body
    state = dataclasses.replace(tc.initial_state((tracked[0], tracked[1], 0.0), 0.0, sigma_xy=0.20), confirmed=True)
    new, ob = tc.observe(state, scan, smap, p, 0.0)
    assert ob.candidates == 2 and ob.ambiguous and ob.z is None, ob
    assert not new.confirmed


def test_bad_crowded_needs_the_body_nearest_the_prediction(smap):
    """A body is crowded only by the body nearest the prediction. Tracking the uncovered car of the two-car scene
    (the other turned 90 degrees, 0.02 m west of it): the hidden car's cluster, which takes in the west end of the
    tracked car's north face, spans more than the tracked car's own, and its plausible boxes, pulled toward the
    tracked car, overlap every plausible box of the tracked car's, so a rule without that guard drops the tracked
    car and the update lands 0.17 m off it. With it both stay bodies: ambiguous."""
    p = fx.params()
    other = (TWO_CARS_OTHER[0] - (0.242 + 0.02), TWO_CARS_OTHER[1], math.pi / 2)
    scan = _raycast_bodies(TWO_CARS_LIDAR, [(fx.GRIPPER, TWO_CARS_OTHER), (fx.GRIPPER, other)],
                           np.random.default_rng(1))
    dyn = scan.subset(smap.dynamic(scan.xy))
    groups = tc.clusters(dyn.xy, dyn.ranges, scan.angle_increment, p.cluster)
    small, big = sorted(groups, key=lambda g: tc.diameter(dyn.xy[g]))
    assert tc.diameter(dyn.xy[small]) < tc.diameter(dyn.xy[big]) and \
        fx.GRIPPER.contains(dyn.xy[small], *TWO_CARS_OTHER, margin=0.03).all()  # the tracked car spans less
    state = dataclasses.replace(tc.initial_state(TWO_CARS_OTHER, 0.0, sigma_xy=0.08), confirmed=True)
    new, ob = tc.observe(state, scan, smap, p, 0.0)
    assert ob.ambiguous and ob.candidates == 2 and ob.z is None, ob
    assert not new.confirmed


def test_bad_crowded_needs_the_smaller_body(smap):
    """A body is crowded only by a body that spans more. The L3 back-off with the prediction 0.10 m off toward
    the block: the block's fit is now the body nearest the prediction, and every plausible box of the car's
    overlaps every one of the block's, so a rule without that guard drops the car and the update lands on the
    block's fit, 0.14 m off the car.
    With it the car is never crowded by the block, and the block is not crowded by a car that is not the
    nearest: ambiguous (uncertain, never the block)."""
    p = fx.params()
    car = tuple(a + 0.4 * (b - a) for a, b in zip(A11_L3_FROM, A11_L3_TO))
    toward = np.subtract(A11_L3_BLOCK[:2], car[:2]) / math.dist(A11_L3_BLOCK[:2], car[:2])
    predicted = (car[0] + 0.10 * toward[0], car[1] + 0.10 * toward[1], car[2])
    scan = _raycast_bodies(A11_L3_LIDAR, [(fx.GRIPPER, car), (BLOCK_5CM, A11_L3_BLOCK)], np.random.default_rng(1))
    state = dataclasses.replace(tc.initial_state(predicted, 0.0, sigma_xy=0.05), confirmed=True)
    new, ob = tc.observe(state, scan, smap, p, 0.0)
    assert ob.ambiguous and ob.candidates == 2 and ob.z is None, ob
    assert not new.confirmed


def test_bad_decoy_beside_the_car_is_still_ambiguous_with_support(smap):
    """The support rule keeps a real second car: camera_01 0.30 m beside the backing car, both their fits on
    their own returns, both in a wide gate: ambiguous, no update."""
    p = fx.params()
    rng = np.random.default_rng(11)
    car = _backing_car(0.25)
    c, s = math.cos(A11_YAW), math.sin(A11_YAW)
    decoy = (car[0] - 0.30 * s, car[1] + 0.30 * c, A11_YAW)
    scan = _raycast_bodies(A11_LIDAR, [(fx.GRIPPER, car), (fx.CAMERA_CAR, decoy)], rng)
    state = dataclasses.replace(tc.initial_state(car, 0.0, sigma_xy=0.20), confirmed=True)
    new, ob = tc.observe(state, scan, smap, p, 0.0)
    assert ob.ambiguous and ob.z is None, ob
    assert not new.confirmed


def _beside(car, lateral_m):
    c, s = math.cos(car[2]), math.sin(car[2])
    return car[0] - lateral_m * s, car[1] + lateral_m * c, car[2]


def test_bad_second_car_touching_the_car_is_ambiguous_with_a_short_rest(smap):
    """camera_01 touching the backing car's side: one oversize cluster whose fit lands on camera_01 (0.23 m off).
    The rest, the car's own visible returns, is shorter than the box's short side but holds its own box fit (a
    body): ambiguous, never the part, which a wide gate would take."""
    p = fx.params()
    car = _backing_car(0.25)
    split = 0
    for seed in (3, 4, 5):
        rng = np.random.default_rng(seed)
        scan = _raycast_bodies(A11_LIDAR, [(fx.GRIPPER, car), (fx.CAMERA_CAR, _beside(car, 0.24))], rng)
        state = dataclasses.replace(tc.initial_state(car, 0.0, sigma_xy=0.20), confirmed=True)
        new, ob = tc.observe(state, scan, smap, p, 0.0)
        assert ob.ambiguous and ob.z is None, (seed, ob)
        assert not new.confirmed
        split += ob.oversize_in_gate
    assert split >= 1  # the oversize split exercised, not missed


def test_bad_long_unmapped_plank_touching_the_car_is_ambiguous(smap):
    """An unmapped 0.8 m plank along the backing car's side, linked into one oversize cluster with it, whose fit is
    pulled along the plank. The rest off the fitted box is no body (a line does not hold the car's box) but longer
    than the box's short side: ambiguous, never the part. (A scan whose plank breaks into car-sized pieces is A10's
    case, not this rule's: at seed 5 one piece fits 0.11 m off and is taken, before and after the rule.)"""
    p = fx.params()
    car = _backing_car(0.25)
    linked = 0
    for seed in range(3, 9):
        rng = np.random.default_rng(seed)
        scan = _raycast_bodies(A11_LIDAR, [(fx.GRIPPER, car), (tc.Box(0.8, 0.04), _beside(car, 0.13))], rng)
        dyn = scan.subset(smap.dynamic(scan.xy))
        if not any(tc.size_class(dyn.xy[g], fx.GRIPPER, p.cluster) == "oversize"
                   for g in tc.clusters(dyn.xy, dyn.ranges, scan.angle_increment, p.cluster)):
            continue
        linked += 1
        state = dataclasses.replace(tc.initial_state(car, 0.0, sigma_xy=0.03), confirmed=True)
        new, ob = tc.observe(state, scan, smap, p, 0.0)
        assert ob.ambiguous and ob.z is None, (seed, ob)
        assert not new.confirmed
    assert linked >= 3, linked


def test_bad_pick_candidate_needs_exactly_one_body():
    """Unmergeable candidates: the one body is the update; no body or two bodies is none (ambiguous)."""
    a, b, c = np.array([0, 1]), np.array([5, 6]), np.array([9, 10])
    never = lambda idx: False  # noqa: E731
    assert tc.pick_candidate([a, b], never, never) == (None, 2)
    assert tc.pick_candidate([a, b, c], never, lambda idx: idx is not c) == (None, 3)
    assert tc.pick_candidate([], never, never) == (None, 0)
    merged, n = tc.pick_candidate([a, b], never, lambda idx: idx is b)
    assert merged is b and n == 1
    merged, n = tc.pick_candidate([a], never, never)
    assert merged is a and n == 1
    merged, n = tc.pick_candidate([b, a], lambda idx: True, never)
    assert list(merged) == [0, 1, 5, 6] and n == 1


def test_bad_pick_candidate_drops_only_a_crowded_body():
    """Two bodies or more: a body crowded by another body is dropped; the one left is the update. None crowded,
    each crowded, or a body crowded only by a cluster that is no body: ambiguous."""
    a, b, c = np.array([0, 1]), np.array([5, 6]), np.array([9, 10])
    never = lambda idx: False  # noqa: E731
    body = lambda idx: True  # noqa: E731
    merged, n = tc.pick_candidate([a, b], never, body, crowded=lambda s, o: s is a)
    assert merged is b and n == 1
    merged, n = tc.pick_candidate([b, a], never, body, crowded=lambda s, o: s is a and o is b)
    assert merged is b and n == 1
    assert tc.pick_candidate([a, b], never, body, crowded=lambda s, o: False) == (None, 2)
    assert tc.pick_candidate([a, b], never, body, crowded=lambda s, o: True) == (None, 2)
    assert tc.pick_candidate([a, b, c], never, body, crowded=lambda s, o: s is a) == (None, 3)
    assert tc.pick_candidate([a, b, c], never, lambda idx: idx is not c, crowded=lambda s, o: o is c) == (None, 3)
    assert tc.pick_candidate([a, b], never, body) == (None, 2)  # no crowded rule: two bodies


def test_decoy_ahead_outside_the_gate_is_not_ambiguous(doc, smap):
    """A decoy 0.7 m ahead is outside the gate of a fresh track: the gripper's cluster is the update."""
    seg = fx.segment(doc, "decoy_ahead")
    p = fx.params()
    for scan in seg["scans"]:
        t = scan["tick_wall"]
        truth = fx.truth_at(seg, t, doc["tracked"])
        state = tc.initial_state(truth, t, sigma_xy=0.10)
        _, ob = tc.observe(state, fx.points_of(seg, scan, doc["observer"]), smap, p, t)
        assert not ob.ambiguous and ob.z is not None
        assert math.hypot(ob.z[0] - truth[0], ob.z[1] - truth[1]) < 0.05


# ------------------------------------------------------------------------------------- the ok rule


def _good_observer():
    return tc.ObserverView(localization_ok=True, localization_epoch=3, localization_age_s=0.2, guard_mode="idle",
                           guard_age_s=0.2)


def _good_state():
    return dataclasses.replace(tc.initial_state((1.0, 1.0, 0.0), 0.0, sigma_xy=0.03), confirmed=True)


def test_ok_rule_rejects_each_row_in_order():
    p = fx.params()
    good, state = _good_observer(), _good_state()
    bad = [
        (dataclasses.replace(good, localization_ok=False), 3, state, "observer_lost"),
        (dataclasses.replace(good, localization_ok=None), 3, state, "observer_lost"),
        (dataclasses.replace(good, localization_age_s=1.5), 3, state, "observer_lost"),
        (dataclasses.replace(good, localization_age_s=None), 3, state, "observer_lost"),
        (good, 4, state, "observer_epoch"),
        (good, None, state, "observer_epoch"),
        (dataclasses.replace(good, guard_mode="nav"), 3, state, "observer_moving"),
        (dataclasses.replace(good, guard_mode=None), 3, state, "observer_moving"),
        (dataclasses.replace(good, guard_age_s=2.0), 3, state, "observer_moving"),
        (dataclasses.replace(good, guard_mode="timed"), 3, state, "observer_moving"),
        # an estop is still only when it interrupted an idle guard
        (dataclasses.replace(good, guard_mode="estop"), 3, state, "observer_moving"),
        (dataclasses.replace(good, guard_mode="estop", guard_before_estop="nav"), 3, state, "observer_moving"),
        (dataclasses.replace(good, guard_mode="estop", guard_before_estop="idle", guard_age_s=2.0), 3, state,
         "observer_moving"),
        (good, 3, dataclasses.replace(state, ambiguous=True), "ambiguous"),
        (good, 3, dataclasses.replace(state, lost=True), "lost"),
        (good, 3, None, "lost"),
        (good, 3, tc.initial_state((1.0, 1.0, 0.0), 0.0, sigma_xy=0.2), "sigma"),
        (good, 3, dataclasses.replace(state, confirmed=False), "unconfirmed"),
        # the first failing row wins
        (dataclasses.replace(good, guard_mode="nav"), 4, dataclasses.replace(state, lost=True), "observer_epoch"),
    ]
    for observer, epoch, st, reason in bad:
        assert tc.ok_rule(observer, epoch, st, 1.0, p) == (False, reason), reason
    assert tc.ok_rule(good, 3, state, 1.0, p) == (True, None)
    # a run reset estops every car, the parked observer too: an estop latched over an idle guard is standing still
    still_estop = dataclasses.replace(good, guard_mode="estop", guard_before_estop="idle")
    assert tc.ok_rule(still_estop, 3, state, 1.0, p) == (True, None)
    assert set(r for *_, r in bad) == set(tc.REASONS)


# ------------------------------------------------------------------------------------- confirmation


def _feed(monitor, events):
    for kind, t, payload in events:
        if kind == "cmd":
            monitor = monitor.on_cmd(t, payload[0], payload[1], 0.0)
        else:
            monitor = monitor.on_time(t).on_measurement(t, payload, False)
    return monitor


def _confirm_events(follow, v=0.25, duration=0.3, scan_hz=7.2, lag_s=0.18, noise=0.005, heading=0.0, seed=1):
    """A 0.3 s timed move as the guard sends it (10 Hz commands, then zeros) and the measured centres of a car
    that moves `follow` times as far (first-order lag), in direction heading, with noise."""
    rng = np.random.default_rng(seed)
    events, t = [], 0.0
    for k in range(int(duration * 10) + 1):
        events.append(("cmd", 1.0 + k * 0.1, (v, 0.0) if k * 0.1 < duration - 1e-9 else (0.0, 0.0)))
    for k in range(int(3.0 * scan_hz)):
        t = k / scan_hz
        moved = 0.0
        if t > 1.0:
            # a first-order lag preserves the commanded integral: s(t) = v * (on time) minus the lag still owed
            on = min(t, 1.0 + duration) - 1.0
            s = v * (on - lag_s * (1 - math.exp(-on / lag_s)))
            if t > 1.0 + duration:
                owed = v * lag_s * (1 - math.exp(-duration / lag_s))
                s += owed * (1 - math.exp(-(t - 1.0 - duration) / lag_s))
            moved = follow * s
        z = (1.0 + moved * math.cos(heading) + rng.normal(0, noise), 1.0 + moved * math.sin(heading) +
             rng.normal(0, noise))
        events.append(("scan", t, z))
    return sorted(events, key=lambda e: e[1])


def test_confirm_rejects_a_decoy_that_does_not_move():
    result = _feed(tc.ConfirmMonitor(), _confirm_events(follow=0.0)).result
    assert result is not None and not result.passed, result
    assert result.ratio < 0.5


def test_confirm_rejects_a_track_moving_the_wrong_way():
    backwards = _feed(tc.ConfirmMonitor(), _confirm_events(follow=0.7, heading=math.pi)).result
    sideways = _feed(tc.ConfirmMonitor(), _confirm_events(follow=0.7, heading=math.pi / 2)).result
    # 45 degrees off: the along-track ratio alone (about 0.7) would pass, the sideways part must not
    diagonal = _feed(tc.ConfirmMonitor(), _confirm_events(follow=1.0, heading=math.pi / 4)).result
    assert not backwards.passed and backwards.ratio < 0
    assert not sideways.passed
    assert 0.5 <= diagonal.ratio <= 1.5 and not diagonal.passed, diagonal


def test_confirm_rejects_too_far_and_too_small():
    assert not _feed(tc.ConfirmMonitor(), _confirm_events(follow=2.0)).result.passed
    small = _feed(tc.ConfirmMonitor(), _confirm_events(follow=1.0, v=0.05)).result
    assert not small.passed and small.reason == "the command moved too little"


def test_confirm_rejects_an_ambiguous_move():
    monitor = tc.ConfirmMonitor()
    for kind, t, payload in _confirm_events(follow=0.7):
        if kind == "cmd":
            monitor = monitor.on_cmd(t, payload[0], payload[1], 0.0)
        else:
            monitor = monitor.on_time(t).on_measurement(t, payload, 1.1 < t < 1.3)
    assert not monitor.result.passed and monitor.result.reason == "ambiguous during the move"


def test_confirm_passes_a_car_that_follows():
    for follow in (0.6, 1.0, 1.3):
        result = _feed(tc.ConfirmMonitor(), _confirm_events(follow=follow)).result
        assert result.passed, (follow, result)
        assert result.ratio == pytest.approx(follow, abs=0.15)


def test_confirm_passes_the_recorded_drives(doc):
    """The recorded drives through the gripper car's guard confirm from its measured centres (the commanded speed
    is about 1.5 x the emulated car's: the ratio is about 0.66)."""
    for name in ("drive_corridor_east", "drive_arc", "drive_corridor_north"):
        seg = fx.segment(doc, name)
        out = fx.run_track(doc, seg)
        measured = {t: ob.z for t, _, ob, _ in out}
        monitor = tc.ConfirmMonitor()
        yaw0 = fx.truth_at(seg, seg["scans"][0]["tick_wall"], doc["tracked"])[2]
        for kind, t, payload in fx.events(seg):
            if kind == "cmd":
                monitor = monitor.on_cmd(t, payload[0], payload[1], yaw0)
            else:
                monitor = monitor.on_time(t).on_measurement(t, measured[t], False)
        assert monitor.result is not None and monitor.result.passed, (name, monitor.result)
        assert 0.5 <= monitor.result.ratio <= 0.85, (name, monitor.result)


# ------------------------------------------------------------------------------------- accuracy vs truth


def _m2(z, truth, R):
    nu = np.asarray(z, dtype=float) - np.asarray(truth[:2], dtype=float)
    return float(nu @ np.linalg.solve(np.asarray(R, dtype=float), nu))


def test_static_measurement_error(doc, smap):
    """The fitted centre of the gripper's cluster vs truth, with a wrong predicted yaw: the centre comes from the
    data, the prediction gives only the yaw. Its covariance (+ the floor) holds the error."""
    p = fx.params()
    errors, m2 = [], []
    for seg in _visible_scenes(doc):
        for scan in seg["scans"]:
            sp, dyn = _dynamic(seg, scan, doc, smap)
            x, y, yaw = fx.truth_at(seg, scan["tick_wall"], doc["tracked"])
            on = fx.GRIPPER.contains(dyn.xy, x, y, yaw, margin=0.05)
            for dyaw in (-0.1, 0.1):
                fit = tc.fit_centre(sp, dyn.beam[on], fx.GRIPPER, yaw + dyaw, p)
                errors.append(math.hypot(fit.centre[0] - x, fit.centre[1] - y))
                m2.append(_m2(fit.centre, (x, y), fit.cov + np.eye(2) * tc.meas_sigma(p, 1.0) ** 2))
    assert np.median(errors) < 0.015 and max(errors) < 0.03, (np.median(errors), max(errors))
    assert max(m2) < tc.CHI2_2DOF_997, max(m2)


def _raycast_scan(origin, box, pose, background, occluder=None, beams=360):
    """A noiseless scan from origin: each beam's range to the box at pose, else background(theta); occluder(theta)
    (inf where there is none) in front of both."""
    inc = 2 * math.pi / beams
    theta = -math.pi + np.arange(beams) * inc
    dirs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    t = tc.ray_boxes(origin, dirs, box, [pose[:2]], pose[2])[0]
    ranges = np.where(np.isfinite(t), t, background(theta))
    if occluder is not None:
        ranges = np.minimum(ranges, occluder(theta))
    return tc.scan_points(ranges, -math.pi, inc, 0.05, 12.0, (origin[0], origin[1], 0.0)), np.isfinite(t)


def test_fit_spread_follows_what_the_scan_fixes():
    """The car's south face seen from 1 m (laser below it). The east third of the face is hidden by an occluder
    0.5 m out. With the wall behind the car, the beam past the face's west end bounds the box: one clean end and
    the known length fix the centre along the face. With no return past the west end either, nothing bounds it:
    the spread along the face is wide, so the EKF keeps its prediction there. Across the face it stays tight."""
    p = fx.params()
    origin, pose = (2.0, 0.0), (2.0, 1.0, 0.0)
    box = fx.GRIPPER
    east = math.atan2(1.0 - box.width_m / 2, box.length_m / 2)  # the face's east end, seen from the laser
    split = math.atan2(1.0 - box.width_m / 2, box.length_m / 6)  # a third of the face in from its east end

    def wall(theta):
        s = np.sin(theta)
        return np.where(s > 0.05, 3.0 / np.where(s > 0.05, s, 1.0), np.inf)

    def occluder(theta):
        return np.where((theta > east - 0.15) & (theta < split), 0.5, np.inf)

    def nothing(theta):
        return np.full_like(theta, np.inf)

    cases = {"clean": (wall, None), "east_hidden": (wall, occluder), "east_hidden_west_open": (nothing, occluder)}
    spread = {}
    for name, (bg, occ) in cases.items():
        scan, on_box = _raycast_scan(origin, box, pose, bg, occ)
        own = np.nonzero(on_box[scan.beam] & (scan.ranges > 0.6))[0]
        assert 6 <= len(own) <= (18 if occ is None else 13), (name, len(own))
        fit = tc.fit_centre(scan, scan.beam[own], box, 0.0, p)
        along, across = math.sqrt(fit.cov[0, 0]), math.sqrt(fit.cov[1, 1])
        assert across < 0.015, (name, across)
        assert _m2(fit.centre, pose, fit.cov + np.eye(2) * tc.meas_sigma(p, 1.0) ** 2) < tc.CHI2_2DOF_997, name
        spread[name] = along
        if name != "east_hidden_west_open":
            assert math.hypot(fit.centre[0] - pose[0], fit.centre[1] - pose[1]) < 0.015, (name, fit.centre)
    # one bounded end holds it half as firmly as two (0.0085 / 0.013 m when written); no bounded end: 0.045 m
    assert spread["clean"] < 0.012 and spread["east_hidden"] < 0.02, spread
    assert spread["east_hidden_west_open"] > 2.5 * spread["east_hidden"], spread
    assert spread["east_hidden_west_open"] > 0.03, spread


def test_fit_through_counts_the_beams_seen_past_a_box():
    """The car's south face seen from 1 m, the wall 3 m out behind it. The box at the car's place is seen through
    by no beam (its face's returns are its own); the box 0.15 m east of it overhangs the face's east end, where the
    beams return from the wall beyond it: several see through it. One 0.10 m north (behind the face) hides behind
    the car's own returns: none see through it, though it no longer holds them."""
    p = fx.params()
    origin, pose, box = (2.0, 0.0), (2.0, 1.0, 0.0), fx.GRIPPER

    def wall(theta):
        s = np.sin(theta)
        return np.where(s > 0.05, 3.0 / np.where(s > 0.05, s, 1.0), np.inf)

    scan, on_box = _raycast_scan(origin, box, pose, wall, None)
    own = np.nonzero(on_box[scan.beam] & (scan.ranges > 0.6))[0]
    fit = tc.fit_centre(scan, scan.beam[own], box, 0.0, p)
    assert fit.through.shape == fit.costs.shape

    def at(dx, dy):
        k = int(np.argmin(np.hypot(fit.centres[:, 0] - pose[0] - dx, fit.centres[:, 1] - pose[1] - dy)))
        assert math.hypot(fit.centres[k, 0] - pose[0] - dx, fit.centres[k, 1] - pose[1] - dy) < 0.006, (dx, dy)
        return k

    true, east, north = at(0.0, 0.0), at(0.15, 0.0), at(0.0, 0.10)
    assert fit.through[true] == 0 and fit.supports[true] >= p.min_support, (fit.through[true], fit.supports[true])
    assert fit.through[east] >= 3, fit.through[east]
    assert fit.through[north] == 0 and fit.supports[north] < p.min_support, (fit.through[north], fit.supports[north])


def test_measurement_does_not_follow_the_prediction(doc, smap):
    """The bug this design avoids: a centre built from the cluster's own beams keeps the predicted position along
    a face. Here the predicted position is 10 cm off along the visible face; the centre must not move."""
    seg = fx.segment(doc, "south_1m")
    scan = seg["scans"][0]
    t = scan["tick_wall"]
    truth = fx.truth_at(seg, t, doc["tracked"])
    p = fx.params()
    zs = []
    for dx in (-0.10, 0.0, 0.10):
        state = tc.initial_state((truth[0] + dx, truth[1], truth[2]), t, sigma_xy=0.15)
        _, ob = tc.observe(state, fx.points_of(seg, scan, doc["observer"]), smap, p, t)
        zs.append(ob.z)
    assert max(abs(z[0] - zs[1][0]) for z in zs) < 1e-6
    assert math.hypot(zs[1][0] - truth[0], zs[1][1] - truth[1]) < 0.04


def test_measurement_beside_a_parked_car(doc, smap):
    """drive_behind_crate starts 4 cm east of camera_01 parked on the map: the clearance subtracts the gripper's
    returns next to it. The fit scores those beams by their ranges (they lie on the box), so the centre is not
    pulled east (a face-bias correction over the cluster's beams was off by 7 to 9 cm)."""
    seg = fx.segment(doc, "drive_behind_crate")
    t_move = min(c["arrival"] for c in seg["cmd"] if abs(c["v"]) > 1e-6)
    p = fx.params()
    for scan in [s for s in seg["scans"] if s["tick_wall"] < t_move]:
        t = scan["tick_wall"]
        truth = fx.truth_at(seg, t, doc["tracked"])
        sp, dyn = _dynamic(seg, scan, doc, smap)
        n_car = int(fx.GRIPPER.contains(sp.xy, *truth, margin=0.05).sum())
        assert len(dyn.xy) < n_car  # the case: some of the car's returns are subtracted
        _, ob = tc.observe(tc.initial_state(truth, t, sigma_xy=0.10), sp, smap, p, t)
        assert math.hypot(ob.z[0] - truth[0], ob.z[1] - truth[1]) < 0.025, ob.z
        assert _m2(ob.z, truth, ob.R) < tc.CHI2_2DOF_997


def test_drive_tracking_error(doc, smap):
    """The EKF over the recorded drives (from truth at the first scan): position and yaw error vs truth."""
    for name in ("drive_corridor_east", "drive_arc", "drive_corridor_north"):
        out = fx.run_track(doc, fx.segment(doc, name), smap=smap)
        assert not any(st.lost or st.ambiguous for _, st, _, _ in out), name
        pos = np.array([math.hypot(st.x[0] - tr[0], st.x[1] - tr[1]) for _, st, _, tr in out])
        yaw = np.array([abs(tc.wrap(st.x[2] - tr[2])) for _, st, _, tr in out if abs(st.x[tc.IV]) > 0.05])
        assert np.median(pos) < 0.02 and np.percentile(pos, 95) < 0.04 and pos.max() < 0.05, (name, pos)
        assert np.median(yaw) < 0.10 and np.percentile(yaw, 95) < 0.25, (name, yaw)
        final = out[-1][1]
        assert 0.4 <= final.x[tc.IGV] <= 0.9, (name, final.x)  # the emulated car runs at about 0.66 x the command


def test_occlusion_coasts_then_lost_and_unconfirmed(doc, smap):
    """drive_behind_crate: the car drives into crate_1's shadow. The track coasts, then is lost (ok false), and
    when the car comes back out it is re-acquired unconfirmed; no update is ever far from truth."""
    p = fx.params()
    out = fx.run_track(doc, fx.segment(doc, "drive_behind_crate"), smap=smap)
    lost_at = [t for t, st, _, _ in out if st.lost]
    assert lost_at, "the car never got lost behind the crate"
    first_lost = lost_at[0]
    last_update_before = max(st.last_update for t, st, _, _ in out if t < first_lost)
    assert first_lost - last_update_before <= p.coast_s + 0.2
    for t, st, ob, tr in out:
        if ob.z is not None:
            assert math.hypot(ob.z[0] - tr[0], ob.z[1] - tr[1]) < 0.06
            assert _m2(ob.z, tr, ob.R) < tc.CHI2_2DOF_997
        if not st.lost:
            assert math.hypot(st.x[0] - tr[0], st.x[1] - tr[1]) < 0.05
        if st.lost:
            assert tc.ok_rule(_good_observer(), 3, st, 1.0, p) == (False, "lost")
            assert not st.confirmed
    after = [st for t, st, _, _ in out if t > lost_at[-1]]
    if after:
        assert not any(st.confirmed for st in after)


def test_lost_track_reacquires_only_near_its_last_estimate(doc, smap):
    seg = fx.segment(doc, "south_1m")
    scan = seg["scans"][0]
    t = scan["tick_wall"]
    truth = fx.truth_at(seg, t, doc["tracked"])
    p = fx.params()
    far = dataclasses.replace(tc.initial_state((truth[0] + 0.5, truth[1], truth[2]), t, sigma_xy=0.5), lost=True)
    new, ob = tc.observe(far, fx.points_of(seg, scan, doc["observer"]), smap, p, t)
    assert ob.z is None and new.lost
    near = dataclasses.replace(tc.initial_state((truth[0] + 0.1, truth[1], truth[2]), t, sigma_xy=0.5), lost=True,
                               confirmed=True)
    new, ob = tc.observe(near, fx.points_of(seg, scan, doc["observer"]), smap, p, t)
    assert ob.z is not None and not new.lost and not new.confirmed


# ------------------------------------------------------------------------------------- the rest


def test_strip_free(smap):
    box = fx.GRIPPER
    assert tc.strip_free(smap, box, (1.5, 0.55, 0.0), 0.10)  # the corridor, heading east
    assert not tc.strip_free(smap, box, (3.75, 0.55, 0.0), 0.10)  # 0.25 m from the east wall
    assert not tc.strip_free(smap, box, (2.6, 1.78, math.pi / 2), 0.10)  # nose against crate_1's south face
    assert not tc.strip_free(smap, box, (2.25, 1.0, 0.0), 0.10)  # post_1 ahead


def test_scan_points_drop_invalid_beams():
    ranges = [1.0, float("inf"), float("nan"), 0.01, 20.0, 2.0]
    sp = tc.scan_points(ranges, 0.0, 0.5, 0.05, 12.0, (1.0, 2.0, math.pi / 2))
    assert sp.beam.tolist() == [0, 5]
    np.testing.assert_allclose(sp.xy[0], [1.0, 3.0], atol=1e-12)
    assert np.isinf(sp.beam_range[1:5]).all() and sp.beam_range[5] == 2.0


def test_validation():
    with pytest.raises(ValueError):
        tc.Box(0.0, 0.2)
    with pytest.raises(ValueError):
        tc.Box(0.26, float("nan"))
    with pytest.raises(ValueError):
        tc.StaticMap.build(fx.rasterize(), fx.boundary(), 0.0, fx.GRIPPER, fx.INITIAL, 0.1)


def test_unknown_cells_are_not_static():
    grid = tc.Grid(np.full((20, 20), -1, dtype=np.int16), 0.05, 0.0, 0.0)
    smap = tc.StaticMap.build(grid, (0.0, 0.0, 1.0, 1.0), 0.05, fx.GRIPPER, (5.0, 5.0, 0.0), 0.1)
    assert not smap.static(np.array([[0.5, 0.5]])).any()


def test_core_returns_new_values(doc, smap):
    seg = fx.segment(doc, "south_1m")
    scan = seg["scans"][0]
    t = scan["tick_wall"]
    state = tc.initial_state(fx.truth_at(seg, t, doc["tracked"]), t)
    x, P = state.x.copy(), state.P.copy()
    tc.predict(state, t + 0.1, (0.2, 0.0), fx.params())
    tc.observe(state, fx.points_of(seg, scan, doc["observer"]), smap, fx.params(), t)
    np.testing.assert_array_equal(state.x, x)
    np.testing.assert_array_equal(state.P, P)
