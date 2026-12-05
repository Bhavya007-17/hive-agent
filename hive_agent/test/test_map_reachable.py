"""B5: map_area's reachable area (a policy radius around the start that is larger than the walled field the car
stands in): the cells the car can reach without crossing a wall seen on the map, the walls that bound them, and the
coverage, candidates and area map counted over them only. A box area (reachable false) is unchanged (A7)."""
import math

import numpy as np
import pytest

from hive_agent.skills.mapping import candidates as cd, frontiers as fr, grid as gd

RES = 0.05
BOX = gd.Area(0.0, 0.0, 3.0, 3.0)
HALF_WIDTH = 0.0835   # half the real lidar car's body.width_m 0.167


def field(gap_m=0.0, inside=gd.FREE):
    """A 3 m box map: a walled field from 0.5 to 1.6 m (1-cell walls), free (or `inside`) within, unknown outside;
    an opening of gap_m in the east wall around y = 1.05."""
    n = int(round(3.0 / RES))
    data = np.full((n, n), gd.UNKNOWN, dtype=np.int8)
    lo, hi = int(0.5 / RES), int(1.6 / RES)
    data[lo:hi + 1, lo:hi + 1] = gd.OCCUPIED
    data[lo + 1:hi, lo + 1:hi] = inside
    if gap_m > 0:
        half = int(round(gap_m / RES / 2))
        mid = int(1.05 / RES)
        data[mid - half:mid + half, hi] = gd.FREE
        data[mid - half:mid + half, hi + 1:hi + 4] = gd.FREE   # the floor the lidar saw through the opening
    return gd.Grid(data, fr.GridMeta(width=n, height=n, resolution=RES, origin_x=0.0, origin_y=0.0))


def test_the_walled_field_is_the_reachable_area():
    grid = field()
    mask = gd.reachable(grid, BOX, (1.0, 1.0), HALF_WIDTH)
    lo, hi = int(0.5 / RES), int(1.6 / RES)
    assert mask[lo:hi + 1, lo:hi + 1].all()                      # the field and its walls
    assert mask.sum() == (hi - lo + 1) ** 2                      # nothing beyond them
    assert gd.coverage(grid, BOX) < 0.2                          # the box: never 0.95 in this field
    assert gd.coverage(grid, BOX, mask) == 1.0                   # the reachable area: all of it seen


def test_a_gap_narrower_than_the_car_seals_and_a_wide_one_leaks():
    narrow = field(gap_m=0.10)
    mask = gd.reachable(narrow, BOX, (1.0, 1.0), HALF_WIDTH)
    hi = int(1.6 / RES)
    assert not mask[:, hi + 2:].any() and gd.coverage(narrow, BOX, mask) == 1.0   # sealed: the floor seen beyond
    wide = field(gap_m=0.40)
    mask = gd.reachable(wide, BOX, (1.0, 1.0), HALF_WIDTH)
    assert mask[int(1.05 / RES), int(2.5 / RES)]                 # ... a car-wide opening lets the unknown beyond in
    assert gd.coverage(wide, BOX, mask) < 0.5


def test_unknown_inside_the_field_counts_and_the_robots_own_cells_never_block():
    grid = field(inside=gd.UNKNOWN)
    data = np.array(grid.data)
    data[int(1.0 / RES), int(1.0 / RES) + 2] = gd.OCCUPIED      # the car's own return, 0.1 m from its centre
    data[int(1.0 / RES), int(1.0 / RES)] = gd.FREE
    grid = gd.Grid(data, grid.meta)
    mask = gd.reachable(grid, BOX, (1.0, 1.0), HALF_WIDTH)
    assert mask[int(1.5 / RES), int(1.5 / RES)]                  # the far corner of the field is reached
    assert gd.coverage(grid, BOX, mask) < 0.2


def test_refusals():
    grid = field()
    with pytest.raises(ValueError, match="outside"):
        gd.reachable(grid, BOX, (3.5, 1.0), HALF_WIDTH)
    with pytest.raises(ValueError, match="no cells"):
        gd.coverage(grid, BOX, np.zeros((60, 60), dtype=bool))


def test_area_map_unknown_regions_gain_and_candidates_use_the_mask(tmp_path):
    grid = field(gap_m=0.10)
    mask = gd.reachable(grid, BOX, (1.0, 1.0), HALF_WIDTH)
    out = gd.save_area_map(grid, BOX, tmp_path / "m", mask)
    pgm = (tmp_path / "area" / "m.pgm").read_bytes()
    pixels = np.flipud(np.frombuffer(pgm.split(b"255\n", 1)[1], dtype=np.uint8).reshape(60, 60))
    assert out.name == "m" and (pixels[~mask] == 0).all() and (pixels[mask] != 205).all()
    assert gd.unknown_regions(grid, BOX, 1, mask=mask) == []
    assert gd.unknown_regions(grid, BOX, 1)                       # the box has unknown regions
    assert cd.est_gain(grid, BOX, 1.0, 1.0, 8.0, 72, mask) == 0
    assert gd.in_mask(grid, BOX, mask, 1.0, 1.0) and not gd.in_mask(grid, BOX, mask, 2.5, 1.0)
    params = cd.Params(min_frontier_m=0.05, segment_m=1.0, standoff_m=0.3, margin_m=0.1, robot_radius_m=0.1,
                       failed_radius_m=0.3, new_evidence_cells=10, range_m=8.0)
    assert cd.rejection(grid, BOX, params, 2.0, 1.05, (), mask) == "outside_reachable"
    found, rejected = cd.propose(grid, BOX, params, (), 0, mask)
    assert found == [] and rejected                                # the only frontier lies beyond the sealed gap
    assert cd.propose(grid, BOX, params, (), 0)[0]                 # the box would send the car there


def test_a_box_area_is_unchanged():
    grid = field()
    assert gd.coverage(grid, BOX) == gd.coverage(grid, BOX, None)
    assert cd.est_gain(grid, BOX, 1.0, 1.0, 8.0, 72) == cd.est_gain(grid, BOX, 1.0, 1.0, 8.0, 72, None)
    assert math.isclose(gd.coverage(grid, BOX), float(np.count_nonzero(gd.area_view(grid, BOX)[0] != gd.UNKNOWN))
                        / 3600)


@pytest.mark.parametrize("flag", ["true", 1, None, "yes"])
def test_the_arena_refuses_a_reachable_flag_that_is_not_a_bool(flag):
    from pydantic import ValidationError
    from hive_agent.teach.model import MapAreaBox
    with pytest.raises(ValidationError):
        MapAreaBox(x_min=0.0, y_min=0.0, x_max=3.0, y_max=3.0, reachable=flag)
    assert MapAreaBox(x_min=0.0, y_min=0.0, x_max=3.0, y_max=3.0, reachable=True).reachable is True
    assert MapAreaBox(x_min=0.0, y_min=0.0, x_max=3.0, y_max=3.0).reachable is False
