"""map_area's pure mapping pieces (A7), refusals first: the saved-map parser (map_saver's trinary .pgm + .yaml in
OccupancyGrid order), coverage of an area, unknown regions, frontier clusters (cross-checked against the vendored
synapse helper), observation poses, the rejection rules (a planted candidate outside the boundary is rejected) and
the est_gain / path ranking. Saved grids: two maps the emulated lidar_01 wrote in the A7 pilot (m0 at the start mark,
m3 after two goals) and synthetic grids whose answers are known by construction."""
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from hive_agent.skills.mapping import candidates as cd
from hive_agent.skills.mapping import frontiers as fr
from hive_agent.skills.mapping import grid as gd

DATA = Path(__file__).resolve().parent / "data" / "a7_maps"
RES = 0.05
ARENA = gd.Area(0.0, 0.0, 4.0, 3.0)  # the laptop arena's boundary (arena/arena.laptop.yaml)
SQUARE = gd.Area(0.0, 0.0, 3.0, 3.0)
PARAMS = cd.Params(min_frontier_m=0.25, segment_m=1.0, standoff_m=0.5, margin_m=0.2, robot_radius_m=0.27,
                   failed_radius_m=0.3, new_evidence_cells=10, range_m=12.0, rays=720)


def grid_of(data, origin=(0.0, 0.0)):
    data = np.asarray(data, dtype=np.int8)
    return gd.Grid(data=data, meta=fr.GridMeta(data.shape[1], data.shape[0], RES, origin[0], origin[1]))


def half_known(width=60, height=60, free_cols=30):
    """x < free_cols * RES free, the rest unknown (data[my, mx], row 0 = lowest y)."""
    data = np.full((height, width), gd.UNKNOWN, dtype=np.int8)
    data[:, :free_cols] = gd.FREE
    return data


@pytest.fixture(scope="module")
def m0():
    return gd.load_map(DATA / "m0")


@pytest.fixture(scope="module")
def m3():
    return gd.load_map(DATA / "m3")


def copy_map(tmp_path, name="m3"):
    for ext in ("pgm", "yaml"):
        shutil.copy(DATA / f"{name}.{ext}", tmp_path / f"{name}.{ext}")
    return tmp_path / name


# ------------------------------------------------------------------ the map file parser


def test_a_missing_map_file_is_refused(tmp_path):
    base = copy_map(tmp_path)
    (tmp_path / "m3.pgm").unlink()
    with pytest.raises(gd.MapFileError, match="no map file m3.pgm"):
        gd.load_map(base)


@pytest.mark.parametrize("old, new, expect", [
    ("image: m3.pgm", "image: other.pgm", "names image 'other.pgm', not m3.pgm"),
    ("mode: trinary", "mode: scale", "mode 'scale' is not trinary"),
    ("negate: 0", "negate: 2", "negate 2 is not 0 or 1"),
    ("origin: [-0.048, -0.100, 0]", "origin: [-0.048, -0.100, 0.5]", "origin yaw 0.5 is not 0"),
    ("origin: [-0.048, -0.100, 0]", "origin: [-0.048, .nan, 0]", "are not a map's"),
    ("resolution: 0.050", "resolution: 0", "are not a map's"),
    ("free_thresh: 0.196", "free_thresh: 0.7", "free_thresh 0.7 / occupied_thresh 0.65"),
    ("occupied_thresh: 0.65", "occupied_thresh: 1.5", "free_thresh 0.196 / occupied_thresh 1.5"),
    ("negate: 0", "negate: 0\nnegate: 1", "duplicate"),
])
def test_a_bad_map_yaml_is_refused(tmp_path, old, new, expect):
    base = copy_map(tmp_path)
    meta = tmp_path / "m3.yaml"
    text = meta.read_text()
    assert old in text
    meta.write_text(text.replace(old, new))
    with pytest.raises(gd.MapFileError, match=expect):
        gd.load_map(base)


def test_a_missing_map_yaml_key_is_refused(tmp_path):
    base = copy_map(tmp_path)
    meta = tmp_path / "m3.yaml"
    meta.write_text("\n".join(line for line in meta.read_text().splitlines() if not line.startswith("free_thresh")))
    with pytest.raises(gd.MapFileError, match="missing free_thresh"):
        gd.load_map(base)


def test_a_map_image_that_is_not_an_image_is_refused(tmp_path):
    base = copy_map(tmp_path)
    (tmp_path / "m3.pgm").write_bytes(b"not a pgm")
    with pytest.raises(gd.MapFileError, match="is not a grey map image"):
        gd.load_map(base)


def test_a_saved_map_parses_in_occupancy_grid_order(m3):
    gray = cv2.imread(str(DATA / "m3.pgm"), cv2.IMREAD_UNCHANGED)
    assert m3.meta == fr.GridMeta(width=86, height=63, resolution=0.05, origin_x=-0.048, origin_y=-0.1)
    assert m3.data.shape == (63, 86) and m3.data.dtype == np.int8
    expect = np.vectorize({254: gd.FREE, 0: gd.OCCUPIED, 205: gd.UNKNOWN}.get)(gray)
    assert np.array_equal(m3.data, np.flipud(expect))  # image row 0 is the top (highest y); grid row 0 the lowest
    values, counts = np.unique(m3.data, return_counts=True)
    assert dict(zip(values.tolist(), counts.tolist())) == {-1: 477, 0: 4413, 100: 528}


def test_a_grid_is_read_only(m3):
    with pytest.raises(ValueError):
        m3.data[0, 0] = gd.FREE


def test_a_grid_refuses_values_other_than_unknown_free_occupied():
    with pytest.raises(ValueError, match="values"):
        grid_of(np.full((4, 4), 50))


def test_value_at_uses_floor_cells_and_unknown_off_the_map():
    g = grid_of(half_known(), origin=(-1.0, 0.0))
    assert g.value_at(-0.99, 0.01) == gd.FREE
    assert g.value_at(-1.01, 0.01) == gd.UNKNOWN  # off the map (int() truncation would say cell 0)
    assert g.value_at(0.6, 1.0) == gd.UNKNOWN


def test_map_ref_names_the_image_by_path_and_sha256(tmp_path):
    base = copy_map(tmp_path)
    ref = gd.map_ref(base, tmp_path)
    assert ref["id"] == "m3" and ref["path"] == "m3.pgm" and len(ref["sha256"]) == 64


# ------------------------------------------------------------------ the area's map (A9: the map the Executive serves)


def _served_known_fraction(name):
    """(width, height, known cells / all cells) of a written map, read here as the Executive reads it (the PGM bytes
    and map_server's trinary rule with the yaml's thresholds), not through grid.load_map."""
    import yaml
    data = Path(f"{name}.pgm").read_bytes()
    head, sep, body = data.partition(b"\n255\n")
    magic, dims = head.split(b"\n", 1)
    width, height = (int(v) for v in dims.split())
    assert magic == b"P5" and sep and len(body) == width * height
    meta = yaml.safe_load(Path(f"{name}.yaml").read_text(encoding="utf-8"))
    occ = 1.0 - np.frombuffer(body, dtype=np.uint8) / 255.0
    known = (occ > meta["occupied_thresh"]) | (occ < meta["free_thresh"])
    return width, height, float(np.count_nonzero(known)) / (width * height)


def test_the_area_map_holds_exactly_the_cells_coverage_counts(tmp_path):
    base = copy_map(tmp_path)
    before = (tmp_path / "m3.pgm").read_bytes(), (tmp_path / "m3.yaml").read_bytes()
    g = gd.load_map(base)
    name = gd.save_area_map(g, ARENA, base)
    assert Path(name) == tmp_path / "area" / "m3"
    crop, (view, _, _) = gd.load_map(name), gd.area_view(g, ARENA)
    assert np.array_equal(crop.data, view)
    assert gd.area_lattice(crop, ARENA) == (0, 0, view.shape[1], view.shape[0])
    assert gd.coverage(crop, ARENA) == gd.coverage(g, ARENA)
    width, height, known = _served_known_fraction(name)
    assert (width, height) == (view.shape[1], view.shape[0])
    assert known == pytest.approx(gd.coverage(g, ARENA), abs=1e-12)
    assert ((tmp_path / "m3.pgm").read_bytes(), (tmp_path / "m3.yaml").read_bytes()) == before  # the full map stays


def test_the_area_map_is_smaller_than_a_saved_map_that_reaches_past_the_area(tmp_path):
    base = copy_map(tmp_path)
    g = gd.load_map(base)
    _, _, full = _served_known_fraction(base)
    _, _, area = _served_known_fraction(gd.save_area_map(g, SQUARE, base))
    assert area == pytest.approx(gd.coverage(g, SQUARE), abs=1e-12) and abs(full - area) > 0.01


def test_area_cells_off_the_map_are_written_unknown(tmp_path):
    g = grid_of(np.full((20, 20), gd.FREE, dtype=np.int8), origin=(0.5, 0.5))  # free from 0.5 to 1.5 m
    area = gd.Area(0.0, 0.0, 1.0, 1.0)
    name = gd.save_area_map(g, area, tmp_path / "maps" / "map_final")
    crop = gd.load_map(name)
    assert crop.data.shape == (20, 20) and (crop.meta.origin_x, crop.meta.origin_y) == (0.0, 0.0)
    assert np.count_nonzero(crop.data == gd.FREE) == 100 and np.count_nonzero(crop.data == gd.UNKNOWN) == 300
    assert gd.coverage(crop, area) == gd.coverage(g, area) == 0.25
    assert _served_known_fraction(name)[2] == 0.25


def test_the_area_map_yaml_names_its_own_image_beside_it(tmp_path):
    base = copy_map(tmp_path)
    name = gd.save_area_map(gd.load_map(base), ARENA, base)
    meta = Path(f"{name}.yaml").read_text(encoding="utf-8")
    assert "image: m3.pgm" in meta and "mode: trinary" in meta and "negate: 0" in meta
    assert gd.map_ref(name, tmp_path)["path"] == "area/m3.pgm" and gd.map_ref(name, tmp_path)["id"] == "m3"
    assert sorted(p.name for p in (tmp_path / "area").iterdir()) == ["m3.pgm", "m3.yaml"]  # no temporary left


def test_an_area_without_cells_writes_no_area_map(tmp_path):
    base = copy_map(tmp_path)
    with pytest.raises(ValueError, match="no cells"):
        gd.save_area_map(gd.load_map(base), gd.Area(1.0, 1.0, 1.0, 1.0), base)
    assert not (tmp_path / "area").exists()


# ------------------------------------------------------------------ coverage, known cells, unknown regions


def test_an_empty_area_is_refused():
    with pytest.raises(ValueError, match="no cells"):
        gd.coverage(grid_of(half_known()), gd.Area(1.0, 1.0, 1.0, 1.0))


def test_coverage_is_known_cells_over_the_area_cells():
    g = grid_of(half_known())
    assert gd.coverage(g, SQUARE) == pytest.approx(0.5)
    assert gd.coverage(g, gd.Area(0.0, 0.0, 6.0, 3.0)) == pytest.approx(0.25)  # area cells off the map are unknown
    assert gd.coverage(g, gd.Area(0.0, 0.0, 1.5, 3.0)) == pytest.approx(1.0)


def test_occupied_cells_count_as_known():
    data = half_known()
    data[:, 30:] = gd.OCCUPIED
    assert gd.coverage(grid_of(data), SQUARE) == pytest.approx(1.0)


def test_pilot_coverage_is_below_then_above_the_target(m0, m3):
    assert gd.coverage(m0, ARENA) < 0.3
    assert gd.coverage(m3, ARENA) >= 0.95


def test_known_near_counts_known_cells_in_a_disc():
    g = grid_of(half_known())
    centres = [(fr.cell_to_world(mx, my, g.meta)) for my in range(60) for mx in range(60)]
    disc = sum(1 for x, y in centres if math.hypot(x - 1.0, y - 1.5) <= 0.3)
    assert disc > 100
    assert gd.known_near(g, 1.0, 1.5, 0.3) == disc
    assert gd.known_near(g, 2.5, 1.5, 0.3) == 0


def test_unknown_regions_are_metre_bboxes_largest_first():
    data = half_known()
    data[0:4, 0:4] = gd.UNKNOWN  # a 16-cell pocket at the origin corner
    data[10:11, 10:11] = gd.UNKNOWN  # 1 cell: below min_cells
    regions = gd.unknown_regions(grid_of(data), SQUARE, min_cells=4)
    assert regions == [{"x_min": 1.5, "y_min": 0.0, "x_max": 3.0, "y_max": 3.0, "cells": 1800},
                       {"x_min": 0.0, "y_min": 0.0, "x_max": 0.2, "y_max": 0.2, "cells": 16}]
    assert gd.unknown_regions(grid_of(data), SQUARE, min_cells=4, limit=1) == regions[:1]
    assert gd.unknown_regions(grid_of(np.zeros((60, 60))), SQUARE, min_cells=4) == []


# ------------------------------------------------------------------ frontier clusters and observation poses


def test_frontier_clusters_match_the_vendored_find_frontiers(m0, m3):
    for g in (m0, m3, grid_of(half_known())):
        for size in (0.1, 0.25, 0.5):
            assert len(cd.frontier_clusters(g, size)) == len(fr.find_frontiers(g.flat(), g.meta, size))


def test_a_straight_frontier_is_one_cluster_cut_into_segments():
    g = grid_of(half_known())
    clusters = cd.frontier_clusters(g, 0.25)
    assert len(clusters) == 1 and sorted(clusters[0]) == [(29, my) for my in range(60)]
    segs = cd.segments(clusters[0], g, 1.0)
    assert [sorted(s) for s in segs] == [[(29, my) for my in range(k * 20, k * 20 + 20)] for k in range(3)]


def test_an_observation_pose_stands_off_toward_free_space_facing_the_frontier():
    g = grid_of(half_known())
    seg = [(29, my) for my in range(20)]
    (ax, ay), (x, y, yaw) = cd.observation_pose(seg, g, 0.5)
    assert (ax, ay) == pytest.approx((1.475, 0.475))
    assert (x, y, yaw) == pytest.approx((0.975, 0.475, 0.0))


def test_an_observation_pose_faces_back_along_the_free_direction():
    g = grid_of(np.fliplr(half_known()))  # free on the right: x >= 1.5
    seg = [(30, my) for my in range(20, 40)]
    (ax, ay), (x, y, yaw) = cd.observation_pose(seg, g, 0.5)
    assert (x, y) == pytest.approx((ax + 0.5, ay)) and abs(abs(yaw) - math.pi) < 1e-9


# ------------------------------------------------------------------ rejection rules (each shown rejecting first)


def test_a_planted_pose_outside_the_boundary_minus_margin_is_rejected():
    g = grid_of(half_known())
    assert cd.rejection(g, SQUARE, PARAMS, 2.9, 1.5, ()) == "outside_boundary"
    assert cd.rejection(g, SQUARE, PARAMS, -0.5, 1.5, ()) == "outside_boundary"
    assert cd.rejection(g, SQUARE, PARAMS, 1.0, 0.1, ()) == "outside_boundary"  # inside the area, inside the margin
    assert cd.rejection(g, SQUARE, PARAMS, 1.0, 1.5, ()) is None


def test_a_pose_on_an_unknown_cell_is_rejected():
    g = grid_of(half_known())
    assert cd.rejection(g, SQUARE, PARAMS, 2.0, 1.5, ()) == "pose_unknown"
    assert cd.rejection(g, SQUARE, PARAMS, 1.2, 1.5, ()) is None


def test_a_pose_in_inflated_obstacle_space_is_rejected():
    data = half_known()
    data[30, 24] = gd.OCCUPIED  # cell centre (1.225, 1.525)
    g = grid_of(data)
    assert cd.rejection(g, SQUARE, PARAMS, 1.0, 1.5, ()) == "in_inflated_obstacle"  # 0.23 m < 0.27 m
    assert cd.rejection(g, SQUARE, PARAMS, 1.225, 1.525, ()) == "in_inflated_obstacle"  # on the obstacle
    assert cd.rejection(g, SQUARE, PARAMS, 0.7, 1.5, ()) is None  # 0.53 m


def test_a_pose_near_a_failed_candidate_without_new_evidence_is_rejected():
    before = grid_of(half_known())
    failed = cd.Tried(id="c1_0", x=1.4, y=1.5, kind="failed", code="no_path",
                      known_near=gd.known_near(before, 1.4, 1.5, 0.3))
    assert cd.rejection(before, SQUARE, PARAMS, 1.3, 1.5, (failed,)) == "near_failed"
    assert cd.rejection(before, SQUARE, PARAMS, 0.9, 1.5, (failed,)) is None  # 0.5 m away
    after = grid_of(half_known(free_cols=40))  # the map grew around the failed pose: new evidence
    assert cd.rejection(after, SQUARE, PARAMS, 1.3, 1.5, (failed,)) is None


def test_a_pose_near_a_visited_goal_without_new_evidence_is_rejected():
    g = grid_of(half_known())
    visited = cd.Tried(id="c1_1", x=1.0, y=1.5, kind="visited", code=None, known_near=gd.known_near(g, 1.0, 1.5, 0.3))
    assert cd.rejection(g, SQUARE, PARAMS, 1.1, 1.5, (visited,)) == "near_visited"


# ------------------------------------------------------------------ est_gain


def test_est_gain_counts_the_unknown_area_cells_the_lidar_can_see():
    g = grid_of(half_known())
    gain = cd.est_gain(g, SQUARE, 0.975, 1.475, 12.0, 720)
    assert 0.97 * 1800 <= gain <= 1800


def test_est_gain_stops_at_occupied_cells():
    data = half_known()
    data[:, 40] = gd.OCCUPIED  # a wall at x = 2.0
    gain = cd.est_gain(grid_of(data), SQUARE, 0.975, 1.475, 12.0, 720)
    assert 0.95 * 600 <= gain <= 600  # columns 30..39 only


def test_est_gain_is_bounded_by_the_lidar_range():
    gain = cd.est_gain(grid_of(half_known()), SQUARE, 0.975, 1.475, 1.0, 720)
    assert 0 < gain < 0.25 * 1800


def test_est_gain_ignores_unknown_cells_outside_the_area():
    data = np.full((60, 70), gd.UNKNOWN, dtype=np.int8)
    data[:, :66] = gd.FREE  # all area cells known; unknown only beyond x = 3.3
    assert cd.est_gain(grid_of(data), SQUARE, 2.5, 1.5, 12.0, 720) == 0


# ------------------------------------------------------------------ propose, rank, fallback


def test_propose_makes_one_candidate_per_segment():
    found, rejected = cd.propose(grid_of(half_known()), SQUARE, PARAMS, (), 1)
    assert rejected == []
    assert [c.id for c in found] == ["c1_0", "c1_1", "c1_2"]
    for c in found:
        assert c.x == pytest.approx(0.975) and c.yaw == pytest.approx(0.0) and c.est_gain > 0 and c.path_len_m is None


def test_propose_rejects_a_planted_candidate_outside_the_boundary():
    data = half_known()
    data[30:, 30:50] = gd.FREE  # the upper half is free out to x = 2.5, past the area's x_max = 2.0
    area = gd.Area(0.0, 0.0, 2.0, 3.0)
    found, rejected = cd.propose(grid_of(data), area, PARAMS, (), 2)
    inner = area.shrunk(PARAMS.margin_m)
    outside = [r for r in rejected if r.reason == "outside_boundary"]
    assert outside and all(not inner.contains(r.x, r.y) for r in outside)
    assert any(r.x > area.x_max - PARAMS.margin_m for r in outside)  # the frontier at x = 2.5 stands off to ~2.0
    assert found and all(inner.contains(c.x, c.y) for c in found)
    assert {r.id for r in rejected}.isdisjoint(c.id for c in found)


def test_propose_rejects_a_candidate_that_sees_nothing_new():
    data = np.full((60, 70), gd.UNKNOWN, dtype=np.int8)
    data[:, :66] = gd.FREE
    found, rejected = cd.propose(grid_of(data), SQUARE, dataclass_replace(PARAMS, standoff_m=0.8), (), 1)
    assert found == [] and rejected and {r.reason for r in rejected} == {"no_gain"}


def test_propose_on_the_pilot_start_map_finds_valid_candidates(m0):
    found, _ = cd.propose(m0, ARENA, PARAMS, (), 1)
    assert len(found) >= 2
    inner = ARENA.shrunk(PARAMS.margin_m)
    for c in found:
        assert inner.contains(c.x, c.y) and m0.value_at(c.x, c.y) == gd.FREE and c.est_gain > 0
        assert -math.pi <= c.yaw <= math.pi


def test_propose_on_the_pilot_mapped_arena_rejects_every_remaining_frontier(m3):
    """At 0.98 coverage the frontiers left are past the arena walls (seen through the boundary's gaps) or beside an
    obstacle: real outside-boundary rejections, not planted ones."""
    found, rejected = cd.propose(m3, ARENA, PARAMS, (), 4)
    assert found == []
    reasons = {r.reason for r in rejected}
    assert "outside_boundary" in reasons and reasons <= {"outside_boundary", "in_inflated_obstacle"}
    assert all(not ARENA.contains(r.x, r.y) for r in rejected if r.reason == "outside_boundary")


def candidate(cid, gain, path):
    return cd.Candidate(id=cid, x=1.0, y=1.0, yaw=0.0, est_gain=gain, anchor=(1.5, 1.0), path_len_m=path)


def test_rank_refuses_a_candidate_without_a_path_length():
    with pytest.raises(ValueError, match="no path_len_m"):
        cd.rank([candidate("c1_0", 100, None)])


def test_rank_orders_by_gain_over_one_plus_path_and_ties_by_id():
    ranked = cd.rank([candidate("c1_1", 300, 2.0), candidate("c1_0", 100, 0.0), candidate("c1_2", 200, 0.5)])
    assert [c.id for c in ranked] == ["c1_2", "c1_0", "c1_1"]
    assert cd.fallback_id(ranked) == "c1_2"
    assert ranked[0].as_dict() == {"id": "c1_2", "x": 1.0, "y": 1.0, "yaw": 0.0, "est_gain": 200, "path_len_m": 0.5}


def test_prefilter_keeps_the_best_by_straight_line_distance():
    far, near = candidate("c1_0", 100, None), dataclass_replace(candidate("c1_1", 100, None), x=0.2)
    assert [c.id for c in cd.prefilter([far, near], 0.0, 0.0, 1)] == ["c1_1"]


def dataclass_replace(obj, **changes):
    import dataclasses
    return dataclasses.replace(obj, **changes)


# ------------------------------------------------------------------ the back-off strip (refusals first)

L, W, CLEAR, BACK = 0.26, 0.22, 0.1, 0.3  # the emulated footprint, map_area's clearance and back-off


def free_room():
    return np.full((60, 60), gd.FREE, dtype=np.int8)


def plant(data, x, y, value):
    data[int(y / RES), int(x / RES)] = value
    return data


@pytest.mark.parametrize("x, y, yaw, cell, value, words", [
    (1.5, 1.5, 0.0, (1.5 - L / 2 - 0.2, 1.5), gd.OCCUPIED, "occupied"),
    (1.5, 1.5, 0.0, (1.5 - L / 2 - BACK - 0.05, 1.5 + 0.1), gd.UNKNOWN, "unknown"),
    (1.5, 1.5, 0.0, (1.5 - L / 2 - 0.1, 1.5 + W / 2 + 0.05), gd.OCCUPIED, "occupied"),  # in the side clearance
    (1.5, 1.5, math.pi, (1.5 + L / 2 + 0.2, 1.5), gd.OCCUPIED, "occupied"),               # facing west: east is behind
    (0.3, 1.5, 0.0, None, None, "unknown"),                                              # the strip leaves the map
])
def test_a_back_off_strip_that_is_not_known_free_is_refused(x, y, yaw, cell, value, words):
    data = free_room() if cell is None else plant(free_room(), *cell, value)
    why = cd.backoff_clear(grid_of(data), x, y, yaw, L, W, CLEAR, BACK)
    assert why is not None and words in why, why


def test_a_back_off_strip_that_is_known_free_is_clear_whatever_lies_ahead():
    data = plant(free_room(), 1.5 + L / 2 + 0.05, 1.5, gd.OCCUPIED)  # the obstacle the car is stuck at
    assert cd.backoff_clear(grid_of(data), 1.5, 1.5, 0.0, L, W, CLEAR, BACK) is None
    assert cd.backoff_clear(grid_of(free_room()), 1.5, 1.5, 2.0, L, W, CLEAR, BACK) is None


# ------------------------------------------------------------------ line of sight (A10)


def test_a_sliver_through_an_occupied_cell_corner_blocks_the_sight():
    # bad case first: x + y = 0.598 cuts a 3 mm chord off the top-right corner of cell (5, 5), off the segment's
    # middle; a ray sampled at a quarter cell steps over it, every crossed cell is checked
    data = np.zeros((20, 20), dtype=np.int8)
    data[5, 5] = gd.OCCUPIED
    g = grid_of(data)
    assert gd.sight_blocker((g,), (0.2, 0.398), (0.348, 0.25)) == pytest.approx((0.275, 0.275))
    assert gd.sight_blocker((g,), (0.348, 0.25), (0.2, 0.398)) == pytest.approx((0.275, 0.275))
    assert gd.sight_blocker((g,), (0.2, 0.402), (0.352, 0.25)) is None  # passes outside the corner


def test_a_cell_blocks_only_when_every_grid_marks_it_occupied():
    a, b = np.zeros((20, 20), dtype=np.int8), np.zeros((20, 20), dtype=np.int8)
    a[10, 4] = gd.OCCUPIED   # on the first map only (the tracked car's start footprint)
    b[10, 8] = gd.OCCUPIED   # on the second map only (the observer's own footprint)
    a[10, 14] = b[10, 14] = gd.OCCUPIED
    ga, gb = grid_of(a), grid_of(b)
    assert gd.sight_blocker((ga, gb), (0.1, 0.525), (0.65, 0.525)) is None
    assert gd.sight_blocker((ga, gb), (0.1, 0.525), (0.95, 0.525)) == pytest.approx((0.725, 0.525))
    assert gd.sight_blocker((ga,), (0.1, 0.525), (0.95, 0.525)) == pytest.approx((0.225, 0.525))  # the first


def test_sight_checks_the_end_cells_axis_segments_and_ignores_cells_off_the_map():
    data = np.zeros((20, 20), dtype=np.int8)
    data[0, 0] = data[19, 3] = gd.OCCUPIED
    g = grid_of(data)
    assert gd.sight_blocker((g,), (0.01, 0.01), (0.01, 0.01)) == pytest.approx((0.025, 0.025))  # one cell
    assert gd.sight_blocker((g,), (0.175, 0.3), (0.175, 0.99)) == pytest.approx((0.175, 0.975))  # vertical
    assert gd.sight_blocker((g,), (0.9, 0.975), (0.1, 0.975)) == pytest.approx((0.175, 0.975))  # horizontal
    assert gd.sight_blocker((g,), (-0.5, 0.5), (0.5, 0.5)) is None  # starts off the map
    assert gd.sight_blocker((g,), (0.5, -2.0), (0.5, 3.0)) is None  # crosses the map, nothing on its column


def test_grids_of_different_geometry_are_refused():
    a = grid_of(np.zeros((20, 20), dtype=np.int8))
    for b in (grid_of(np.zeros((20, 21), dtype=np.int8)), grid_of(np.zeros((20, 20), dtype=np.int8), (0.1, 0))):
        with pytest.raises(ValueError, match="geometry"):
            gd.sight_blocker((a, b), (0.1, 0.1), (0.5, 0.5))
    with pytest.raises(ValueError, match="no grid"):
        gd.sight_blocker((), (0.1, 0.1), (0.5, 0.5))
