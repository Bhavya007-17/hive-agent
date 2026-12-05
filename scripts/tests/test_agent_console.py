"""scripts/agent_console.py (Phase B4): a goal in words becomes find_object or pursue_goal; a real car gets one
MISSION REQUEST and nothing is sent without "go"; the loop's steps are printed live from the attempt log."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_console as ac  # noqa: E402
import timeouts_check as tc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("text,skill,params", [
    ("find the red box", "find_object", {"query": "red box"}),
    ("Find a red box!", "find_object", {"query": "red box"}),
    ("look for the green block", "find_object", {"query": "green block"}),
    ("where is the red box?", "find_object", {"query": "red box"}),
    ("where's my red box", "find_object", {"query": "red box"}),
    ("please find the red box", "find_object", {"query": "red box"}),
    ("turn around and tell me what you see", "pursue_goal", {"goal": "turn around and tell me what you see"}),
    ("is there a red box here?", "pursue_goal", {"goal": "is there a red box here?"}),
    ("find 42", "pursue_goal", {"goal": "find 42"}),          # no words to look for: a free-text goal
])
def test_goal_of(text, skill, params):
    assert ac.goal_of(text) == (skill, params)


def test_stop_m_goes_into_find_object_only():
    assert ac.goal_of("find the red box", 0.5) == ("find_object", {"query": "red box", "stop_m": 0.5})
    assert ac.goal_of("drive a square", 0.5) == ("pursue_goal", {"goal": "drive a square"})


class Lines:
    def __init__(self, *lines):
        self.lines = list(lines)

    def next(self):
        return self.lines.pop(0) if self.lines else None

    def poll_stop(self):
        return False


def console(tmp_path, *lines, hardware=False, due=None, calibrate_ok=True):
    env = tc.env_of(REPO, "laptop", "camera_01")
    said, sent, calibrated = [], [], []

    def runner(skill, params, timeout_s, step_dir, should_cancel):
        sent.append((skill, params, timeout_s))
        return {"status": "succeeded", "result": {"found": True, "steps": 7, "source": "fallback",
                                                  "object": {"label": "box", "query": "red box", "range_m": 0.38,
                                                             "bearing_deg": 1.5, "xy_odom": [1, 2],
                                                             "image_ref": "x.jpg"}}}
    c = ac.Console("camera_01", "laptop", env, runner=runner, lines=Lines(*lines), say=said.append,
                   log_path=tmp_path / "console.jsonl", tty=False, hardware=hardware, due=lambda: due,
                   calibrate=lambda d: calibrated.append(d) or calibrate_ok)
    c.run()
    return said, sent, calibrated, [json.loads(x) for x in (tmp_path / "console.jsonl").read_text().splitlines()]


def test_bad_a_real_car_without_go_sends_nothing(tmp_path):
    said, sent, _, log = console(tmp_path, "find the red box", "yes", hardware=True)
    assert sent == [] and "no go: nothing sent" in said
    request = [s for s in said if s.startswith("MISSION REQUEST:")]
    assert len(request) == 1 and log[0]["go"] is False
    assert request[0].startswith("MISSION REQUEST: camera_01 find_object {query: red box} v<=")
    assert " w<=" in request[0] and " r<=" in request[0] and request[0].endswith(
        "— hand near the power switch (the cars have no cmd_vel timeout)")


def test_a_real_car_runs_after_go_and_a_due_calibration_runs_inside_the_mission(tmp_path):
    said, sent, calibrated, log = console(tmp_path, "find the red box", "go", hardware=True, due="no calibration")
    request = [s for s in said if s.startswith("MISSION REQUEST:")][0]
    assert "self-calibration, then find_object" in request
    assert len(calibrated) == 1 and sent[0][:2] == ("find_object", {"query": "red box"})
    assert any(s.startswith("FOUND box (red box): 0.38 m") and "fallback" in s for s in said)
    assert log[0]["go"] is True and log[0]["outcome"]["status"] == "succeeded"


def test_bad_a_failed_calibration_sends_no_goal(tmp_path):
    said, sent, _, _ = console(tmp_path, "find the red box", "go", hardware=True, due="stale", calibrate_ok=False)
    assert sent == [] and "self-calibration failed: the goal is not sent" in said


def test_an_emulated_robot_needs_no_request_and_the_timeout_is_the_skills_bound(tmp_path):
    said, sent, _, _ = console(tmp_path, "look for the red box")
    assert not any(s.startswith("MISSION REQUEST") for s in said)
    env = tc.env_of(REPO, "laptop", "camera_01")
    assert sent[0][2] == ac.fo.elapsed_bound(env) + ac.MARGIN_S


def test_steps_are_printed_from_the_attempt_log(tmp_path):
    runs = tmp_path / "runs"
    goal_log = tmp_path / "skill_goal.log"
    goal_log.write_text("reset: run skill-goal-1\n")
    attempt = runs / "skill-goal-1" / "skill-goal-1-a1.jsonl"
    attempt.parent.mkdir(parents=True)
    lines = [{"kind": "agent_setup", "model": None, "tools": ["look", "scan"], "goal": "find the red box"},
             {"kind": "mcp", "tool": "ros2_subscribe_once"},
             {"kind": "agent_step", "k": 1, "source": "fallback", "tool": "drive", "args": {"m": 1.0},
              "result": {"refused": "blocked", "message": "room for 0.40 m"}},
             {"kind": "agent_step", "k": 2, "source": "model", "tool": "look", "args": {},
              "result": {"detections": []}}]
    attempt.write_text("\n".join(json.dumps(x) for x in lines) + "\n" + '{"kind": "agent_end"')   # a partial line
    tail = ac.Tail(goal_log, runs)
    shown = [ac.step_line(r) for r in tail.new_lines()]
    shown = [s for s in shown if s]
    assert "no model configured: the deterministic policy (fallback)" in shown[0]
    assert shown[1] == "   1 [fallback] drive {\"m\": 1.0} -> REFUSED blocked: room for 0.40 m"
    assert shown[2].startswith("   2 [model] look {} ->")
    assert tail.new_lines() == []                                       # the partial line waits for its end
    with attempt.open("a") as fh:
        fh.write(', "status": "found", "steps": 2}\n')
    assert tail.new_lines()[0]["kind"] == "agent_end"


def test_a_model_step_names_the_endpoint_and_the_model_it_reported():
    """B4.1: a step answered by another endpoint of the chain is never shown as the first endpoint's model."""
    step = {"kind": "agent_step", "k": 3, "source": "model", "tool": "scan", "args": {}, "result": {"looks": 8},
            "llm": {"endpoint": "groq", "model": "openai/gpt-oss-120b", "latency_ms": 900.0}}
    assert ac.step_line(step).startswith("   3 [model groq: openai/gpt-oss-120b] scan {} ->")
    switched = {**step, "source": "fallback", "llm": {"endpoint": "arc", "model": "gpt-oss-120b", "switched": True}}
    assert ac.step_line(switched).startswith("   3 [fallback] scan {} ->")   # the model's reply was not taken
    setup = {"kind": "agent_setup", "model": "arc (gpt-oss-120b) > groq (openai/gpt-oss-120b)", "tools": ["look"],
             "goal": "find the red box"}
    assert "agent: endpoints arc (gpt-oss-120b) > groq (openai/gpt-oss-120b);" in ac.step_line(setup)


def test_a_looks_scene_is_printed_on_its_own_line_labelled_a_description():
    words = "In front: a white wall, touching.\nLeft: open floor."
    look = {"kind": "agent_step", "k": 2, "source": "model", "tool": "look", "args": {},
            "result": {"detections": [], "scene": {"model": "qwen3-vl:4b-instruct", "frame_stamp": 1733.5,
                                                   "text": words, "latency_ms": 1430.0}}}
    first, scene = ac.step_line(look).split("\n")
    assert first.startswith("   2 [model] look {} ->") and "scene" not in first and "white wall" not in first
    assert scene == ("       scene (vision model qwen3-vl:4b-instruct, a description, not a measurement; frame "
                     "1733.5): In front: a white wall, touching. Left: open floor.")
    none = {**look, "result": {"detections": [], "scene": {"absent": "the perception node runs no vision model"}}}
    assert ac.step_line(none).split("\n")[1] == "       scene: none (the perception node runs no vision model)"
    scan = {**look, "tool": "scan", "result": {"looks": 2, "scenes": [
        {"heading_deg": 0.0, "model": "m", "frame_stamp": 1.0, "text": "a"},
        {"heading_deg": 90.0, "model": "m", "frame_stamp": 2.0, "absent": "no answer within 6 s"}]}}
    lines = ac.step_line(scan).split("\n")
    assert lines[1].startswith("       scene at 0 deg (vision model m,") and lines[1].endswith(": a")
    assert lines[2] == "       scene at 90 deg: none (no answer within 6 s)"
    plain = {**look, "result": {"looks": 8}}
    assert "\n" not in ac.step_line(plain)


def test_an_agent_goal_gets_as_long_as_one_envelope_allows():
    """The user, 2026-12-04: no fixed time limit of ours for the agent. The goal's timeout_s (the skill's bound + the
    console's margin) is the envelope's maximum, and the request line names the agent's budget."""
    from hive_agent.core.envelope import TIMEOUT_MAX_S
    env = tc.env_of(REPO, "laptop", "camera_01")
    assert ac.fo.elapsed_bound(env) + ac.MARGIN_S == TIMEOUT_MAX_S
    budget = ac.load_policy(ac.policy_path(env.root)).value("agent.time_budget_s")
    assert f" {budget:g} s " in ac.mission_request("camera_01", env, "find_object", {"query": "red box"}, None)
