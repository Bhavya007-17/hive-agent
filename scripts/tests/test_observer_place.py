"""Tests for scripts/observer_place.py: where the observer parks to see the tracked car's route (phase A10 item 7).

Falsification first: a sample behind a corner the ray only grazes, a ray through unknown cells, a candidate whose
disc holds an occupied or unknown cell or that stands on the route, the tracked car's own mapped footprint, a sample
on an obstacle, an unknown footprint and a route or start the arena does not have are each shown refused or not
counted before a plan is approved. The laptop plan runs on the A7 fixture map of the laptop arena (lidar_01's map):
crate_1 hides the pickup end of the route from lidar_post, so work_area ranks first."""
import json
import math

import numpy as np
import pytest

import observer_place as op
from hive_agent.skills.mapping import frontiers as fr
from hive_agent.skills.mapping import grid as gd

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
M3 = REPO / "hive_agent" / "test" / "data" / "a7_maps" / "m3"  # lidar_01's map of the laptop arena (A7 pilot)
LAPTOP = {"HIVE_FLEET": "laptop"}


def grid(data, res=0.1, ox=0.0, oy=0.0):
    data = np.asarray(data, dtype=np.int8)
    return gd.Grid(data, fr.GridMeta(data.shape[1], data.shape[0], res, ox, oy))


def free(w=20, h=20):
    return np.zeros((h, w), dtype=np.int8)


# ---------------------------------------------------------------- route samples


def test_samples_are_at_most_a_step_apart_and_end_on_the_last_point():
    pts = op.samples([(0.0, 0.0), (0.35, 0.0), (0.35, 0.2)], 0.1)
    assert pts[0] == pytest.approx((0.0, 0.0)) and pts[-1] == pytest.approx((0.35, 0.2))
    gaps = [math.dist(a, b) for a, b in zip(pts, pts[1:])]
    assert max(gaps) <= 0.1 + 1e-9 and min(gaps) > 0.0
    assert (0.35, 0.0) in [tuple(round(v, 9) for v in p) for p in pts]  # the corner is a sample


def test_samples_refuse_a_path_of_one_point_or_a_bad_step():
    with pytest.raises(ValueError):
        op.samples([(0.0, 0.0)], 0.1)
    with pytest.raises(ValueError):
        op.samples([(0.0, 0.0), (1.0, 0.0)], 0.0)


# ---------------------------------------------------------------- line of sight


def test_a_sample_behind_a_corner_the_ray_only_grazes_is_hidden():
    # bad case first: the ray cuts a 3 mm chord off the occupied cell (5, 5)'s corner; a sampled ray misses it
    data = free()
    data[5, 5] = gd.OCCUPIED
    g = grid(data, res=0.05)
    assert op.sight(g, (0.2, 0.398), (0.348, 0.25)) == "hidden"
    assert op.sight(g, (0.2, 0.402), (0.352, 0.25)) == "visible"


def test_a_ray_through_unknown_or_off_the_map_is_not_visible():
    data = free()
    data[10, 5] = gd.UNKNOWN
    g = grid(data)
    assert op.sight(g, (0.05, 1.05), (1.55, 1.05)) == "unknown"  # unknown is never seen through
    assert op.sight(g, (0.05, 0.05), (2.5, 0.05)) == "unknown"   # the end lies off the map
    data[10, 8] = gd.OCCUPIED
    assert op.sight(grid(data), (0.05, 1.05), (1.55, 1.05)) == "hidden"  # an occupied cell outranks unknown
    assert op.sight(g, (0.05, 0.55), (1.55, 0.55)) == "visible"


# ---------------------------------------------------------------- candidates


def test_a_candidate_fits_only_when_every_cell_its_disc_touches_is_free():
    data = free()
    g = grid(data)
    assert op.fits(g, 1.0, 1.0, 0.22)
    data[10, 12] = gd.OCCUPIED  # cell x 1.2..1.3: its near edge is 0.2 m from the candidate
    assert not op.fits(grid(data), 1.0, 1.0, 0.22)
    data[10, 12] = gd.UNKNOWN   # unknown is not free either
    assert not op.fits(grid(data), 1.0, 1.0, 0.22)
    data[10, 12] = gd.FREE
    data[10, 13] = gd.OCCUPIED  # 0.3 m away: outside the disc
    assert op.fits(grid(data), 1.0, 1.0, 0.22)
    assert not op.fits(g, 0.1, 1.0, 0.22)  # the disc leaves the map


def test_distance_to_the_path_is_to_its_segments_not_its_vertices():
    path = [(0.0, 0.0), (2.0, 0.0)]
    assert op.distance_to_path(path, 1.0, 0.4) == pytest.approx(0.4)
    assert op.distance_to_path(path, 2.3, 0.4) == pytest.approx(0.5)


def test_the_lattice_covers_the_zone_with_its_edges():
    pts = op.lattice((0.2, 0.2, 0.5, 0.4), 0.1)
    assert len(pts) == 4 * 3
    assert (0.2, 0.2) in pts and (0.5, 0.4) in pts


def test_the_longest_gap_spans_the_visible_samples_around_a_hidden_run():
    pts = [(i / 10, 0.0) for i in range(11)]
    seen = ["visible"] * 11
    assert op.gaps(pts, seen) == (True, 0.0)
    seen[3:6] = ["hidden", "unknown", "hidden"]
    seen[8] = "hidden"
    ends, gap = op.gaps(pts, seen)
    assert ends and gap == pytest.approx(0.4)  # unseen from the sample at 0.2 m to the one at 0.6 m
    assert op.gaps(pts, seen[:-1] + ["hidden"])[0] is False  # the car stops at the end: it must be seen there
    assert op.gaps(pts, ["unknown"] + seen[1:])[0] is False


def test_a_zone_that_hides_where_the_car_stops_ranks_below_one_that_sees_it():
    # bad case first: A sees more of the route than B, but a cell beside the end hides the arrival from A
    data = free(40, 30)
    data[10, 34] = gd.OCCUPIED                  # x 3.4..3.5, y 1.0..1.1: between A and the route's end
    data[11:14, 11:14] = gd.OCCUPIED            # x 1.1..1.4, y 1.1..1.4: hides a middle stretch from B
    g = grid(data)
    path = [(0.5, 0.5), (3.5, 0.5)]
    pts = op.samples(path, 0.1)
    zones = {"A": (3.4, 1.5, 3.4, 1.5), "B": (0.5, 2.0, 0.5, 2.0)}
    rows = op.rank_zones(g, zones, pts, path, free_radius=0.22, route_clear=0.44)
    by = {r["zone"]: r for r in rows}
    assert by["A"]["visible"] > by["B"]["visible"] and not by["A"]["ends_visible"]
    assert by["B"]["ends_visible"] and by["B"]["longest_gap_m"] > 0
    assert [r["zone"] for r in rows] == ["B", "A"]


def test_zones_rank_by_visible_fraction_then_by_the_farthest_range():
    # a wall at x 1.0..1.1, y 0..1.0 hides the lower route from the west zone
    data = free(40, 30)
    data[0:10, 10] = gd.OCCUPIED
    g = grid(data)
    path = [(1.5, 0.3), (3.5, 0.3)]
    pts = op.samples(path, 0.1)
    zones = {"west": (0.3, 0.3, 0.6, 0.6), "east": (3.0, 1.8, 3.4, 2.2), "near": (2.2, 1.0, 2.8, 1.4),
             "nowhere": (1.5, 0.2, 1.9, 0.5)}  # on the route: no candidate
    rows = op.rank_zones(g, zones, pts, path, free_radius=0.22, route_clear=0.44)
    assert [r["zone"] for r in rows] == ["near", "east", "west", "nowhere"]
    near, east, west, nowhere = rows
    assert near["visible"] == east["visible"] == len(pts) and near["farthest_m"] < east["farthest_m"]
    assert west["hidden"] > 0 and west["fraction"] < 1.0
    assert nowhere["pose"] is None and nowhere["candidates"] == 0
    assert all(op.distance_to_path(path, *r["pose"]) >= 0.44 for r in rows[:3])


# ---------------------------------------------------------------- the plan on a repo root


def plan(**kw):
    args = dict(root=REPO, tracked_id="gripper_01", observer_id="lidar_01", profile="laptop", map_stem=M3,
                route_id="pickup_corridor", at="dropoff_zone", initial_text="0.55,0.55,0.0")
    args.update(kw)
    return op.plan(**args)


def refused(**kw):
    with pytest.raises(op.PlaceError) as info:
        plan(**kw)
    print("REJECTED: " + str(info.value))
    return str(info.value)


def test_an_unknown_footprint_is_refused_not_ready():
    assert "not_ready" in refused(profile="desktop")  # the desktop still lacks the observer's measured values


@pytest.mark.parametrize("kw,text", [
    ({"route_id": "nowhere_corridor"}, "no route nowhere_corridor"),
    ({"at": "pickup_zone"}, "not inside pickup_zone"),           # the operator's start must be inside --at
    ({"initial_text": "0.55,0.55"}, "x,y,yaw"),
    ({"map_stem": REPO / "no_such_map"}, "no map file"),
    ({"observer_id": "camera_01"}, "observer is lidar_01"),
])
def test_a_bad_input_is_refused(kw, text):
    assert text in refused(**kw)


def test_the_tracked_cars_own_mapped_footprint_is_cleared_at_its_start():
    # m3 was mapped with gripper_01 standing at dropoff (0.55, 0.55): its faces are occupied there
    raw = gd.load_map(M3)
    assert raw.value_at(0.55, 0.55) != gd.FREE
    doc = plan()
    assert doc["samples"]["first"] == pytest.approx([0.55, 0.55])
    assert doc["samples"]["off_free"] < 3  # only the pickup block, not the car's own start
    best = doc["zones"][0]
    assert best["first_sample"] == "visible"


def test_a_sample_on_an_obstacle_is_left_out_and_reported():
    # the red block sits on the pickup approach (route end -> pickup_zone centre 3.4, 2.4)
    doc = plan()
    assert doc["samples"]["off_free"] >= 1
    assert doc["samples"]["counted"] == doc["samples"]["total"] - doc["samples"]["off_free"]


def test_the_laptop_observer_parks_in_work_area_not_at_lidar_post():
    doc = plan()
    assert doc["schema"] == "hive.observer-place.v1" and doc["initial"]["evidence"] == "operator"
    rows = {r["zone"]: r for r in doc["zones"]}
    assert doc["zones"][0]["zone"] == "work_area" == doc["best"]["zone"]
    assert rows["lidar_post"]["fraction"] < rows["work_area"]["fraction"]
    assert rows["lidar_post"]["hidden_at"]  # crate_1 hides the pickup end
    assert any(p[1] > 2.0 for p in rows["lidar_post"]["hidden_at"])  # the pickup approach
    assert doc["best"]["ends_visible"] and not rows["lidar_post"]["ends_visible"]
    assert doc["coast_m"] == pytest.approx(5 / 7.2 * 0.8 * 0.3)  # coast_scans / lidar rate * RPP cruise
    # the tracked gripper's and the observer's half-diagonals (URDF footprints, 0.2785 and 0.2635 x 0.167)
    assert doc["route_clearance_m"] == pytest.approx(math.hypot(0.2785 / 2, 0.167 / 2) + math.hypot(0.2635 / 2, 0.167 / 2)
                                                     + op.ROUTE_MARGIN_M)


def test_the_cli_prints_the_ranking_best_first(capsys, tmp_path):
    out = tmp_path / "place.json"
    code = op.main(["gripper_01", "--observer", "lidar_01", "--map", str(M3), "--route", "pickup_corridor",
                    "--at", "dropoff_zone", "--initial", "0.55,0.55,0.0", "--json", str(out)], environ=LAPTOP)
    text = capsys.readouterr().out
    print(text)
    assert code == 0
    lines = [ln for ln in text.splitlines() if ln.startswith(("1 ", "2 "))]
    assert lines[0].split()[1] == "work_area"
    assert "best: work_area" in text and "evidence operator" in text
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["best"]["zone"] == "work_area"
    assert ("the track may be lost" in text) == (doc["best"]["longest_gap_m"] > doc["coast_m"])


def test_no_best_when_no_zone_sees_where_the_car_arrives(monkeypatch, capsys):
    # wall the route's end in on m3 (an annulus 0.30..0.45 m around the pickup approach's end): every zone still
    # sees most of the route, none sees the arrival, so there is no parking pose and the CLI exits 1
    real = gd.load_map
    end = plan()["route"]["path"][-1]

    def walled(stem):
        raw = real(stem)
        data = raw.data.copy()
        meta = raw.meta
        for my in range(meta.height):
            for mx in range(meta.width):
                d = math.dist(end, (meta.origin_x + (mx + 0.5) * meta.resolution,
                                    meta.origin_y + (my + 0.5) * meta.resolution))
                if 0.30 <= d <= 0.45:
                    data[my, mx] = gd.OCCUPIED
        return gd.Grid(data, meta)

    monkeypatch.setattr(gd, "load_map", walled)
    doc = plan()
    last = doc["samples"]["last"]
    assert math.dist(last, end) < 0.30  # the last counted sample is inside the wall
    assert doc["zones"][0]["pose"] is not None and doc["zones"][0]["visible"] > 0
    assert not any(r["ends_visible"] for r in doc["zones"])
    assert doc["best"] is None
    code = op.main(["gripper_01", "--observer", "lidar_01", "--map", str(M3), "--route", "pickup_corridor",
                    "--at", "dropoff_zone", "--initial", "0.55,0.55,0.0"], environ=LAPTOP)
    text = capsys.readouterr().out
    print(text)
    assert code == 1 and "sees both ends of the route" in text and "best:" not in text


def test_the_cli_refuses_with_exit_1(capsys):
    code = op.main(["gripper_01", "--observer", "lidar_01", "--map", str(M3), "--route", "nowhere",
                    "--at", "dropoff_zone", "--initial", "0.55,0.55,0.0"], environ=LAPTOP)
    assert code == 1 and "REFUSED" in capsys.readouterr().err
