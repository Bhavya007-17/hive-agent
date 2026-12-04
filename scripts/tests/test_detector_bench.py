"""B2 detector benchmark (scripts/detector_bench.py): the reference without labels, scoring, the pick, the colour
table, the sheet."""
import cv2
import numpy as np
import pytest

import detector_bench as bench

BOX = [100.0, 100.0, 140.0, 140.0]
DECOY = [300.0, 100.0, 340.0, 140.0]


def b(box, s=0.9):
    return {"bbox": box, "score": s}


def frame(a=(), bb=(), lat=10.0):
    return {"A": list(a), "B": list(bb), "lat_A_ms": lat, "lat_B_ms": lat}


def test_reference_needs_enough_runs_to_agree_and_counts_one_vote_per_run():
    near = [102.0, 101.0, 141.0, 139.0]
    results = {"m1": [frame([b(BOX)]), frame([b(DECOY)])],
               "m2": [frame([b(near)], [b(BOX, 0.8), b(DECOY, 0.3)]), frame()],
               "m3": [frame(bb=[b(DECOY, 0.9), b(BOX, 0.2)]), frame()]}
    refs = bench.reference(results, 2)
    assert refs[0] == BOX            # 3 runs put BOX first (m1 A, m2 A, m2 B); m3 B votes DECOY, its 2nd box is no vote
    assert refs[1] is None           # one run alone is not a reference
    only_low = {"m1": [frame(bb=[b(DECOY, 0.9), b(BOX, 0.1)])], "m2": [frame(bb=[b(DECOY, 0.9), b(BOX, 0.1)])],
                "m3": [frame(bb=[b(DECOY, 0.9), b(BOX, 0.1)])]}
    assert bench.reference(only_low, 1) == [DECOY]   # lower-ranked boxes never vote


def test_score_counts_top_box_hits_false_hits_and_misses():
    refs = [BOX, BOX, None, BOX]
    s = bench.score([[b(BOX), b(DECOY, 0.1)], [], [b(DECOY)], [b(DECOY, 0.9), b(BOX, 0.5)]], refs)
    # frame 1 hit (+1 false), frame 2 miss, frame 3 no REF (+1 false), frame 4 top box on the decoy: miss (+1 false)
    assert s == {"hits": 1, "false_hits": 3, "misses": 2}
    assert bench.score([[b(BOX), b(BOX, 0.5)]], [BOX])["false_hits"] == 0   # both on REF: no false hit


def test_pick_is_by_hits_then_latency_on_the_production_strategy():
    rows = [{"candidate": "slow", "strategy": "A noun+colour", "hits": 9, "latency_median_ms": 90},
            {"candidate": "fast", "strategy": "A noun+colour", "hits": 9, "latency_median_ms": 20},
            {"candidate": "bad", "strategy": "A noun+colour", "hits": 3, "latency_median_ms": 5},
            {"candidate": "raw", "strategy": "B phrase", "hits": 10, "latency_median_ms": 5}]
    assert bench.pick(rows)["candidate"] == "fast"


def test_no_pick_when_no_candidate_finds_the_target_on_the_production_strategy():
    row = {"false_hits": 0, "misses": 20, "latency_p90_ms": 9}
    rows = [{**row, "candidate": "m", "strategy": "A noun+colour", "hits": 0, "latency_median_ms": 5},
            {**row, "candidate": "n", "strategy": "A noun+colour", "hits": 0, "latency_median_ms": 9},
            {**row, "candidate": "m", "strategy": "B phrase", "hits": 20, "latency_median_ms": 5}]
    assert bench.pick(rows) is None
    assert "pick: NONE" in bench.markdown(rows, [None], None, "red toy car", [])


def test_colour_table_reads_the_centre_half_and_the_whole_box():
    rgb = np.full((60, 80, 3), 120, np.uint8)
    rgb[10:50, 10:50] = (230, 120, 20)       # an orange body ...
    rgb[20:40, 20:40] = (240, 240, 240)      # ... with a white window in its centre
    rows = bench.colour_table([{"name": "000", "rgb": rgb}, {"name": "001", "rgb": rgb}],
                              [[10, 10, 50, 50], None], "orange")
    assert len(rows) == 1
    assert rows[0]["inner"]["name"] == "white" and not rows[0]["inner"]["passes"]
    assert rows[0]["whole"]["name"] == "orange" and rows[0]["whole"]["passes"]
    assert rows[0]["whole"]["wanted_share"] == pytest.approx(0.75)


def test_table_and_contact_sheet(tmp_path):
    rgb = np.zeros((60, 80, 3), np.uint8)
    frames = [{"name": f"{i:03d}", "rgb": rgb} for i in range(7)]
    per = [frame([b([10, 10, 30, 30])], lat=10 + i) for i in range(7)]
    refs = [[10, 10, 30, 30]] * 6 + [None]
    rows = bench.table({"m": per}, refs)
    assert rows[0]["hits"] == 6 and rows[0]["false_hits"] == 1 and rows[0]["latency_median_ms"] == 13
    path = tmp_path / "sheet.png"
    bench.contact_sheet(frames, refs, per, path)
    assert cv2.imread(str(path)).shape == (120, 480, 3)   # 2 rows of 6 tiles, the last row padded
    text = bench.markdown(rows, refs, bench.pick(rows), "red toy car", [])
    assert "pick (hits, then latency, strategy A): m" in text and "'red toy car'" in text


def test_a_target_without_a_colour_word_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        bench.main(["--capture", str(tmp_path), "--out", str(tmp_path / "o"), "--target", "toy car"])
    assert "needs a colour word" in capsys.readouterr().err
