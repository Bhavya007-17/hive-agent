"""scripts/b4_checks.py (Phase B4 laptop gate judges): a found run is judged against truth and the console's labels;
each judge refuses a bad case."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b4_checks as bc  # noqa: E402

GOOD_GEO = {"car": [0.62, 2.1, 92.0], "blocked": False, "block": [0.6, 2.6], "bearing_deg": 1.5,
            "front_gap_m": 0.30, "lateral_m": 0.01, "mount_x_m": 0.08, "half_length_m": 0.12}


def transcript(tmp_path, source="fallback", found=True, labels=None):
    labels = labels or [source, source]
    agent = "endpoints default (openai/gpt-oss-120b)" if source == "model" else \
        "no model configured: the deterministic policy (fallback)"
    lines = ["EMULATED: camera_01; the instance's agent decides", "goal: find_object {query: red box}",
             f"  agent: {agent}; tools look, scan; goal: find the red box"]
    lines += [f"  {k + 1:>2} [{lab}] look {{}} -> {{}}" for k, lab in enumerate(labels)]
    lines.append(f"FOUND box (red box): 0.38 m at 1.2 deg, xy_odom [1, 2]; {len(labels)} steps, 80.1 s, {source}; "
                 f"image x.jpg" if found else
                 f"NOT FOUND: failed object_not_found budget; {len(labels)} steps, 300.2 s, {source}")
    path = tmp_path / "console.txt"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_divider_crossing():
    assert bc._segments_cross((2.08, 2.5), (0.6, 2.6), (1.2, 2.1), (1.2, 3.0))
    assert not bc._segments_cross((0.9, 1.5), (0.6, 2.6), (1.2, 2.1), (1.2, 3.0))


def test_a_found_run_stopped_facing_the_block_passes(tmp_path):
    assert bc.judge(GOOD_GEO, transcript(tmp_path), "fallback", 0.35)
    assert bc.judge(GOOD_GEO, transcript(tmp_path, "model"), "model", 0.35)


def test_bad_off_bearing_too_far_touching_or_mislabelled(tmp_path, capsys):
    path = transcript(tmp_path)
    assert not bc.judge({**GOOD_GEO, "bearing_deg": 25.0}, path, "fallback", 0.35)
    assert not bc.judge({**GOOD_GEO, "front_gap_m": 0.60}, path, "fallback", 0.35)
    assert not bc.judge({**GOOD_GEO, "front_gap_m": 0.01}, path, "fallback", 0.35)
    assert not bc.judge(GOOD_GEO, path, "model", 0.35)                       # fallback output is not the model
    assert not bc.judge(GOOD_GEO, transcript(tmp_path, "model", labels=["model", "fallback"]), "model", 0.35)
    assert not bc.judge(GOOD_GEO, transcript(tmp_path, found=False), "fallback", 0.35)
    assert not bc.judge({**GOOD_GEO, "block": None, "bearing_deg": None, "front_gap_m": None}, path, "fallback", 0.35)


def test_a_model_run_whose_steps_name_their_endpoint_passes(tmp_path):
    """B4.1: the console prints the chain on the agent line and each model step's endpoint and reported model."""
    path = tmp_path / "console.txt"
    path.write_text("\n".join([
        "  agent: endpoints arc (gpt-oss-120b) > groq (openai/gpt-oss-120b); tools look, scan; goal: find the red box",
        "   1 [model arc: gpt-oss-120b] scan {\"step_deg\": 45} -> {}",
        "   2 [model groq: openai/gpt-oss-120b] look {} -> {}",
        "FOUND box (red box): 0.38 m at 1.2 deg, xy_odom [1, 2]; 2 steps, 80.1 s, model; image x.jpg"]) + "\n")
    assert bc.judge(GOOD_GEO, path, "model", 0.35)
    assert not bc.judge(GOOD_GEO, path, "fallback", 0.35)
    _, _, _, _, steps = bc._console(path)
    assert len(steps) == 2


def test_the_cli_bad_flag_fails_a_good_run(tmp_path):
    geo = tmp_path / "geo.json"
    geo.write_text(json.dumps(GOOD_GEO))
    path = transcript(tmp_path)
    assert bc.main(["judge", "--geo", str(geo), "--console", str(path), "--source", "fallback"]) == 0
    assert bc.main(["judge", "--geo", str(geo), "--console", str(path), "--source", "fallback", "--bad"]) == 1
