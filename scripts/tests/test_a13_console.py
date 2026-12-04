"""scripts/a13_console.py (Phase A13; scripts/agent_console.py is B4's): the option table, the deterministic parser, and the rules that keep a request
from reaching the instance unless it is one ready option of the table. Bad cases first."""
import dataclasses
import json
import math
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a13_console as ac  # noqa: E402
import timeouts_check as tc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "hive_agent"))
from hive_agent.llm import client as lc  # noqa: E402

CAMERA = "camera_01"
LABELS = ("red_block", "green_block", "blue_block")
READY = {"ready": True, "code": None, "reason": None}


def tree(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(REPO / "robots", root / "robots")
    for name in ("fleet.laptop.yaml", "fleet.desktop.yaml"):
        shutil.copy(REPO / name, root / name)
    (root / "arena").mkdir()
    shutil.copy(REPO / "arena" / "arena.laptop.yaml", root / "arena" / "arena.laptop.yaml")
    return root


def not_ready(code, reason="why"):
    return {"ready": False, "code": code, "reason": reason}


def caps(**skills):
    base = {"capture_image": READY, "inspect_area": READY, "search_object": READY, "approach_object": READY}
    return {"schema": "hive.capabilities.v1", "skills": {**base, **skills}, "areas": ["pickup_zone", "work_area"],
            "routes": [], "places": []}


class Lines:
    """Scripted input: next() gives each line, then None (the end of input); poll_stop() is True once per 'stop'."""

    def __init__(self, *lines, stops=0):
        self._lines, self._stops = list(lines), stops

    def next(self):
        return self._lines.pop(0) if self._lines else None

    def poll_stop(self):
        if self._stops:
            self._stops -= 1
            return True
        return False


class Runner:
    def __init__(self, outcomes=None):
        self.calls, self._outcomes = [], dict(outcomes or {})

    def __call__(self, skill, params, timeout_s, step_dir, should_cancel):
        canceled = should_cancel()
        self.calls.append({"skill": skill, "params": params, "timeout_s": timeout_s, "canceled": canceled})
        if canceled:
            return {"status": "canceled", "error_code": "canceled", "error_message": "", "result": None}
        status, result = self._outcomes.get(skill, ("succeeded", {}))
        return {"status": status, "error_code": "" if status == "succeeded" else result.get("code", "x"),
                "error_message": "", "result": result}


class FakeLlm:
    """Answers one fixed option id (a model that may name an id outside the list)."""

    configured = True

    def __init__(self, option_id):
        self.option_id, self.seen = option_id, []

    def choose(self, options, context, *, fallback_id, prompt="choose"):
        self.seen.append({"options": [o["option_id"] for o in options], "context": context, "prompt": prompt,
                          "fallback": fallback_id})
        return lc.Choice(self.option_id, "the model's reason", "llm", 1)


def console(root, *lines, report=None, runner=None, llm=None, profile="laptop", stops=0, tty=False):
    out = []
    env = tc.env_of(root, profile, CAMERA)
    con = ac.Console(CAMERA, profile, env, report=report or (lambda: caps()), runner=runner or Runner(),
                     llm=llm or lc.LlmClient(None), lines=Lines(*lines, stops=stops), say=out.append,
                     log_path=root / "runs" / "console" / "t.jsonl", tty=tty)
    return con, out


def turns(root):
    path = root / "runs" / "console" / "t.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ------------------------------------------------------------------ never sent


def test_bad_an_llm_choice_outside_the_option_list_never_reaches_the_instance(tmp_path):
    root, runner = tree(tmp_path), Runner()
    con, out = console(root, "drive forward two metres", runner=runner, llm=FakeLlm("drive_forward"))
    con.run()
    assert runner.calls == []
    assert any(line.startswith("option: none") for line in out), out
    turn = turns(root)[0]
    assert turn["choice"]["option_id"] == "drive_forward" and turn["option"] == "none" and turn["steps"] == []


def test_bad_the_real_client_refuses_an_id_outside_the_list_and_falls_back(tmp_path):
    root, runner, bodies = tree(tmp_path), Runner(), []

    def transport(cfg, path, body, timeout):
        bodies.append(body)
        return {"model": "m", "choices": [{"message": {"content": json.dumps(
            {"option_id": "drive_forward", "rationale": "go"})}}]}

    llm = lc.LlmClient(lc.LlmConfig("http://x.invalid/v1", "m"), transport=transport)
    con, out = console(root, "find the red box", runner=runner, llm=llm)
    con.run()
    assert len(bodies) == 2 and bodies[0]["messages"][0]["content"] == lc.PROMPTS["command"][1]
    enum = bodies[0]["response_format"]["json_schema"]["schema"]["properties"]["option_id"]["enum"]
    assert "none" in enum and "drive_forward" not in enum and "search_red_block" in enum
    assert [c["skill"] for c in runner.calls] == ["search_object"]   # the parser's choice, not the model's
    assert "option: search_red_block (fallback)" in out


@pytest.mark.parametrize("request_text, fact", [
    ("pick up the red box", "no gripper"),
    ("go to the drop-off zone", "no pose (localization none)"),
    ("map the arena", "no lidar"),
])
def test_bad_none_sends_nothing_and_prints_the_body_fact(tmp_path, request_text, fact):
    root, runner = tree(tmp_path), Runner()
    con, out = console(root, request_text, runner=runner)
    con.run()
    assert runner.calls == []
    assert "option: none (fallback)" in out
    facts = [line for line in out if line.startswith("none: ")]
    assert len(facts) == 1 and fact in facts[0], out
    assert turns(root)[0]["steps"] == [] and turns(root)[0]["sent"] is False


def test_bad_none_with_no_keyword_prints_every_missing_fact(tmp_path):
    con, out = console(tree(tmp_path), "sing a song")
    con.run()
    facts = [line for line in out if line.startswith("none: ")]
    assert len(facts) == 3 and any("gripper" in f for f in facts) and any("lidar" in f for f in facts)


def test_bad_an_unready_option_stays_listed_and_sends_nothing(tmp_path):
    root, runner = tree(tmp_path), Runner()
    report = caps(inspect_area=not_ready("camera_moved", "area work_area was taught in another camera pose"))
    con, out = console(root, "is there a red block in the work area", runner=runner, report=lambda: report)
    con.run()
    assert runner.calls == []
    assert "option: inspect_work_area_red_block (fallback)" in out
    assert "not ready: camera_moved: area work_area was taught in another camera pose" in out
    listed = {o["id"]: o for o in turns(root)[0]["options"]}
    assert listed["inspect_work_area_red_block"]["code"] == "camera_moved"


def test_bad_no_fleet_report_sends_nothing(tmp_path):
    root, runner = tree(tmp_path), Runner()

    def report():
        raise ac.ConsoleError("/camera_01/agent/control does not answer")

    con, out = console(root, "find the red box", runner=runner, report=report)
    con.run()
    assert runner.calls == [] and any("no fleet report" in line for line in out)
    assert turns(root)[0]["sent"] is False


def test_bad_drive_up_to_it_with_nothing_found_yet_is_none(tmp_path):
    root, runner = tree(tmp_path), Runner()
    con, out = console(root, "drive up to it", runner=runner)
    con.run()
    assert runner.calls == [] and "option: none (fallback)" in out


def test_bad_a_failed_step_stops_the_option(tmp_path):
    root = tree(tmp_path)
    runner = Runner({"search_object": ("failed", {"code": "object_not_present"})})
    con, out = console(root, "find the red block and drive up to it", runner=runner)
    con.run()
    assert [c["skill"] for c in runner.calls] == ["search_object"]
    assert any("the rest not sent" in line for line in out)
    assert [s["outcome"]["status"] for s in turns(root)[0]["steps"]] == ["failed"]


def test_bad_desktop_motion_needs_go(tmp_path):
    root = tree(tmp_path)
    env = tc.env_of(root, "laptop", CAMERA)
    runner, out = Runner(), []
    con = ac.Console(CAMERA, "desktop", env, report=lambda: caps(), runner=runner, llm=lc.LlmClient(None),
                     lines=Lines("find the red box", "no", "find the red box", "go"), say=out.append,
                     log_path=root / "runs" / "console" / "t.jsonl", tty=False)
    con.run()
    requests = [line for line in out if line.startswith("MOTION REQUEST: ")]
    assert len(requests) == 2, out
    assert re.fullmatch(r"MOTION REQUEST: camera_01 search_red_block v<=0 m/s w<=[0-9.]+ rad/s [0-9.]+ s",
                        requests[0]), requests[0]
    assert len(runner.calls) == 1 and "no go: nothing sent" in out


@pytest.mark.parametrize("profile", ["laptop", "desktop"])
def test_bad_an_option_without_an_elapsed_bound_is_not_sent(tmp_path, profile):
    root, runner, out = tree(tmp_path), Runner(), []
    env = tc.env_of(root, "laptop", CAMERA)
    view = env.view()
    view = dataclasses.replace(view, perception=view.perception.model_copy(update={"search_object": None}))
    con = ac.Console(CAMERA, profile, env, report=lambda: caps(), runner=runner, llm=lc.LlmClient(None),
                     lines=Lines("find the red box", "go"), say=out.append,
                     log_path=root / "runs" / "console" / "t.jsonl", tty=False, view=lambda: view)
    con.run()
    assert runner.calls == [] and not any(line.startswith("MOTION REQUEST") for line in out)
    assert any(line.startswith("not sent: no elapsed bound for search_object") for line in out), out


# ------------------------------------------------------------------ the parser


@pytest.mark.parametrize("request_text, last, expect", [
    ("find the red box", None, "search_red_block"),
    ("Where is the green cube?", None, "search_green_block"),
    ("look for blue", None, "search_blue_block"),
    ("drive up to it", "red_block", "approach_red_block"),
    ("approach the blue block", "red_block", "approach_blue_block"),
    ("go to it", "green_block", "approach_green_block"),
    ("find the red box and drive up to it", None, "find_approach_red_block"),
    ("is there a red block in the work area", None, "inspect_work_area_red_block"),
    ("check the pickup zone for a green block", None, "inspect_pickup_zone_green_block"),
    ("take a picture of the work area", None, "capture_work_area"),
    ("a photo of the pickup zone please", None, "capture_pickup_zone"),
    ("pick up the red box", None, "none"),
    ("go to the drop-off zone", "red_block", "none"),
    ("map the arena", None, "none"),
    ("find the yellow box", None, "none"),        # no profiled label
    ("find the red or blue box", None, "none"),   # two labels: not one
    ("is there a red block", None, "none"),       # no area named
    ("take a picture", None, "none"),
])
def test_the_fallback_parser(request_text, last, expect):
    options = ac.build_options(caps(), LABELS)
    pick = ac.fallback_choice(request_text, options, last, LABELS)
    assert pick.option_id == expect, pick
    assert pick.option_id in {o.option_id for o in options}


def test_the_parser_never_names_an_option_the_table_does_not_hold():
    options = ac.build_options({"skills": {"capture_image": READY}, "areas": ["work_area"]}, LABELS)
    assert [o.option_id for o in options] == ["capture_work_area", "none"]
    for text in ("find the red box", "drive up to it", "is there a red block in the work area"):
        pick = ac.fallback_choice(text, options, "red_block", LABELS)
        assert pick.option_id == "none" and "not in this robot's option list" in pick.rationale, pick


# ------------------------------------------------------------------ the table


def test_options_follow_the_report_and_keep_unready_codes():
    report = caps(approach_object=not_ready("approach_untaught", "no stop"))
    table = {o.option_id: o for o in ac.build_options(report, LABELS)}
    assert set(table) == ({f"{k}_{label}" for k in ("search", "approach", "find_approach") for label in LABELS}
                          | {f"inspect_{a}_{label}" for a in ("pickup_zone", "work_area") for label in LABELS}
                          | {"capture_pickup_zone", "capture_work_area", "none"})
    assert table["approach_red_block"].code == "approach_untaught" and not table["approach_red_block"].ready
    assert table["find_approach_red_block"].code == "approach_untaught"
    assert table["search_red_block"].ready and table["search_red_block"].moves
    assert not table["inspect_work_area_red_block"].moves and table["none"].steps == ()
    assert table["find_approach_red_block"].steps == (("search_object", {"label": "red_block"}),
                                                      ("approach_object", {"label": "red_block"}))
    assert table["inspect_work_area_red_block"].steps == (
        ("inspect_area", {"area_id": "work_area", "object_query": {"label": "red_block"}}),)
    assert "not ready: approach_untaught" in table["approach_red_block"].as_llm()["description"]


def test_an_id_that_is_not_an_option_id_is_left_out():
    options = ac.build_options({"skills": {"capture_image": READY}, "areas": ["Work Area", "w" * 60]}, LABELS)
    assert [o.option_id for o in options] == ["none"]


# ------------------------------------------------------------------ running


def test_a_found_label_is_it_and_steps_carry_the_bound_timeout(tmp_path):
    root = tree(tmp_path)
    runner = Runner({"search_object": ("succeeded", {"label": "red_block", "found": True, "image_ref": "i.png"}),
                     "approach_object": ("succeeded", {"label": "red_block", "reached": True})})
    con, out = console(root, "find the red box", "drive up to it", runner=runner)
    con.run()
    assert [(c["skill"], c["params"]) for c in runner.calls] == [("search_object", {"label": "red_block"}),
                                                                 ("approach_object", {"label": "red_block"})]
    env = tc.env_of(root, "laptop", CAMERA)
    for call in runner.calls:
        bound, _ = tc.skill_bound(env, env.view(), call["skill"])
        assert call["timeout_s"] == math.ceil(bound + ac.MARGIN_S)
    log = turns(root)
    assert [t["option"] for t in log] == ["search_red_block", "approach_red_block"]
    assert log[0]["steps"][0]["outcome"]["result"]["image_ref"] == "i.png" and log[0]["sent"] is True
    assert {"request", "options", "choice", "option", "source", "rationale", "steps", "ts"} <= set(log[0])
    assert log[0]["prompt"] == "hive-agent-command-v1" and log[0]["parser"] == "search_red_block"


def test_stop_cancels_the_running_goal_on_a_terminal(tmp_path):
    root, runner = tree(tmp_path), Runner()
    con, out = console(root, "find the red box", runner=runner, stops=1, tty=True)
    con.run()
    assert runner.calls[0]["canceled"] is True and turns(root)[0]["steps"][0]["outcome"]["status"] == "canceled"


def test_piped_input_never_polls_for_stop(tmp_path):
    root, runner = tree(tmp_path), Runner()
    con, _ = console(root, "find the red box", runner=runner, stops=1, tty=False)
    con.run()
    assert runner.calls[0]["canceled"] is False


def test_the_llm_sees_the_options_the_body_and_it(tmp_path):
    root = tree(tmp_path)
    llm = FakeLlm("capture_work_area")
    runner = Runner()
    con, out = console(root, "take a photo of the work area", runner=runner, llm=llm)
    con.run()
    seen = llm.seen[0]
    assert seen["prompt"] == "command" and seen["fallback"] == "capture_work_area" and "none" in seen["options"]
    assert seen["context"]["request"] == "take a photo of the work area"
    assert seen["context"]["body"] == {"gripper": False, "localization": "none", "lidar": False, "camera": True}
    assert "option: capture_work_area (llm)" in out and "rationale: the model's reason" in out
    assert [c["skill"] for c in runner.calls] == ["capture_image"]


def test_the_command_prompt_is_a_prompt_of_the_client():
    version, text = lc.PROMPTS["command"]
    assert version == "hive-agent-command-v1" and "none" in text and "do not declare success" in text
