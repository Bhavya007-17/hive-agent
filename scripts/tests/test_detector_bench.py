"""B2 detector benchmark (scripts/detector_bench.py): the reference without labels, scoring, the pick, the sheet."""
import cv2
import numpy as np

import detector_bench as bench

BOX = [100.0, 100.0, 140.0, 140.0]
DECOY = [300.0, 100.0, 340.0, 140.0]


def frame(a=(), b=(), b_red=True, lat=10.0):
    return {"A": [{"bbox": x} for x in a], "B": [{"bbox": x, "red": b_red} for x in b], "lat_A_ms": lat,
            "lat_B_ms": lat}


def test_reference_needs_enough_runs_to_agree():
    near = [102.0, 101.0, 141.0, 139.0]
    results = {"m1": [frame([BOX]), frame([DECOY])], "m2": [frame([near], [BOX]), frame()],
               "m3": [frame(b=[DECOY], b_red=False), frame()]}
    refs = bench.reference(results, 2)
    assert refs[0] == BOX            # 3 runs agree (m1 A, m2 A, m2 B), the median box; m3's non-red B is no vote
    assert refs[1] is None                              # one run alone is not a reference


def test_score_counts_hits_false_hits_and_misses():
    refs = [BOX, BOX, None]
    s = bench.score([[BOX, DECOY], [], [DECOY]], refs)
    assert s == {"hits": 1, "false_hits": 2, "misses": 1}
    assert bench.score([[BOX, BOX]], [BOX])["false_hits"] == 1   # a second box on the same object is false


def test_pick_is_by_hits_then_latency_on_the_production_strategy():
    rows = [{"candidate": "slow", "strategy": "A box+colour", "hits": 9, "latency_median_ms": 90},
            {"candidate": "fast", "strategy": "A box+colour", "hits": 9, "latency_median_ms": 20},
            {"candidate": "bad", "strategy": "A box+colour", "hits": 3, "latency_median_ms": 5},
            {"candidate": "raw", "strategy": "B red box", "hits": 10, "latency_median_ms": 5}]
    assert bench.pick(rows)["candidate"] == "fast"


def test_table_and_contact_sheet(tmp_path):
    rgb = np.zeros((60, 80, 3), np.uint8)
    frames = [{"name": f"{i:03d}", "rgb": rgb} for i in range(7)]
    per = [frame([[10, 10, 30, 30]], lat=10 + i) for i in range(7)]
    refs = [[10, 10, 30, 30]] * 6 + [None]
    rows = bench.table({"m": per}, refs)
    assert rows[0]["hits"] == 6 and rows[0]["false_hits"] == 1 and rows[0]["latency_median_ms"] == 13
    path = tmp_path / "sheet.png"
    bench.contact_sheet(frames, refs, per, path)
    assert cv2.imread(str(path)).shape == (120, 480, 3)   # 2 rows of 6 tiles, the last row padded
    assert "pick (hits, then latency, strategy A): m" in bench.markdown(rows, refs, bench.pick(rows))
