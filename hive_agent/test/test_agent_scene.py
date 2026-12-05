"""The look's scene (agent/runtime.py, loop.py): a vision model's words about the look's frame reach the planner
labelled as a description, not a measurement; nothing that decides (safety, the verifier, the fallback) reads them.

Degradation first: a perception node without a vision model is not asked; a refused, failed or empty description
is the look's absent scene with its reason, never the look's failure."""
import asyncio
import copy
import dataclasses
import json
from types import SimpleNamespace

from hive_agent.agent import loop as agent_loop
from hive_agent.agent import safety, tools
from hive_agent.agent.runtime import DESCRIBE, DETECT, FLEET_CONTROL, SERVICES, CarRuntime
from hive_agent.agent.world import Pose, World

from agent_fakes import CFG, Sim, SimRuntime, ScriptedModel, limits, perception_doc, snapshot, tool_list
from test_agent_loop import BOUNDS, RED, WALL, make_loop, steps

MODEL_ID = "fake-vl:1b"
WORDS = "ahead: a white wall, near. left: open floor. objects: a red box on the right."


def fc(ok, body):
    return SimpleNamespace(success=True, response={"ok": ok, "result_json": json.dumps(body)})


class FakeCar:
    """The perception node's services and topics as the runtime reaches them through AgenticROS."""

    def __init__(self, scene_model=MODEL_ID, describe=None, detect=None):
        self.scene_model, self.calls = scene_model, []
        self.describe_answer = describe if describe is not None else fc(True, {
            "schema": "hive.perception-describe.v1", "model": MODEL_ID, "frame_stamp": 7.5, "text": WORDS,
            "error": None, "latency_ms": 1430.0})
        self.detect_answer = detect if detect is not None else fc(True, {
            "detections": [], "rejected": [], "frame_stamp": 7.5, "image": "x.png", "backend": "yolo_world",
            "emulated": False, "id_prefix": "d4"})

    async def read(self, topic, mtype, ms):
        if topic == "/hive/perception/state":
            doc = {**perception_doc(1.0, frame_stamp=7.5), "scene_model": self.scene_model}
            return SimpleNamespace(truncated=False, message={"data": json.dumps(doc)})
        if topic == "/hive/behavior/state":
            return SimpleNamespace(truncated=False, message={"data": json.dumps({"behavior": None, "vo": {"ok": True}})})
        return SimpleNamespace(truncated=False, message={"pose": {"pose": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0}, "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0}},
            "covariance": [0.0]}})

    async def service(self, name, stype, args):
        assert SERVICES[name] == stype == FLEET_CONTROL
        self.calls.append((name, json.loads(args["args_json"] or "{}")))
        if name == DETECT:
            return self.detect_answer
        assert name == DESCRIBE and args["command"] == "describe"
        if isinstance(self.describe_answer, Exception):
            raise self.describe_answer
        return self.describe_answer


def look(car, query="red box"):
    rt = CarRuntime(car, CFG, limits())

    async def run():
        await rt.refresh()                               # the loop reads the sensors before every decision
        return await rt.look(query)
    return asyncio.run(run()), car.calls


# ------------------------------------------------------------------ the runtime: absent with a reason, or the words


def test_a_perception_node_without_a_vision_model_is_not_asked():
    out, calls = look(FakeCar(scene_model=None))
    assert out["scene"] == {"absent": "the perception node runs no vision model"}
    assert [name for name, _ in calls] == [DETECT]


def test_a_refused_failed_or_empty_description_is_the_scenes_absence_not_the_looks():
    refused, _ = look(FakeCar(describe=fc(False, {"error": "KeyError: no detect answer 'd4'"})))
    assert refused["scene"]["absent"].startswith("RuntimeError: describe refused: KeyError")
    broken, _ = look(FakeCar(describe=TimeoutError("ros2_service_call took longer than 10 s")))
    assert broken["scene"] == {"model": MODEL_ID, "absent": "TimeoutError: ros2_service_call took longer than 10 s"}
    empty, _ = look(FakeCar(describe=fc(True, {"model": MODEL_ID, "frame_stamp": 7.5, "text": None,
                                                "error": "no answer within 6 s (policy perception.describe)"})))
    assert empty["scene"] == {"model": MODEL_ID, "frame_stamp": 7.5,
                              "absent": "no answer within 6 s (policy perception.describe)"}
    for out in (refused, broken, empty):
        assert "detect_error" not in out and out["free_space"]["measured"]


def test_a_look_carries_the_words_about_the_frame_its_detect_used():
    out, calls = look(FakeCar())
    assert calls == [(DETECT, {"query": "red box"}), (DESCRIBE, {"query": "red box", "id_prefix": "d4"})]
    assert out["scene"] == {"model": MODEL_ID, "frame_stamp": 7.5, "text": WORDS, "latency_ms": 1430.0}
    assert out["frame_stamp"] == out["scene"]["frame_stamp"]


def test_a_look_without_a_query_or_a_detect_describes_the_newest_frame():
    _, calls = look(FakeCar(), query=None)
    assert calls == [(DESCRIBE, {})]
    _, calls = look(FakeCar(detect=fc(False, {"error": "RuntimeError: no colour + depth pair yet"})))
    assert calls[-1] == (DESCRIBE, {"query": "red box"})


def test_the_describe_service_is_in_the_clients_allowlist():
    assert SERVICES[DESCRIBE] == FLEET_CONTROL


# ------------------------------------------------------------------ the loop: shown once, labelled, as a hint


class SceneRuntime(SimRuntime):
    """The sim with a vision model: each look's frame described in fixed words, tagged with the look's number."""

    def __init__(self, sim, lim=None, **kw):
        super().__init__(sim, lim, **kw)
        self.described = 0

    async def refresh(self):
        snap = await super().refresh()
        snap = dataclasses.replace(snap, perception={**snap.perception, "scene_model": MODEL_ID})
        self.last = snap
        return snap

    async def describe(self, query, id_prefix=None):
        self.described += 1
        return {"model": MODEL_ID, "frame_stamp": round(self.sim.t, 3), "text": f"{WORDS} #{self.described}",
                "latency_ms": 900.0}


def scene_loop(sim, model=None, **kw):
    loop, rt, log = make_loop(sim, model, **kw)
    rt2 = SceneRuntime(sim, rt.limits)
    loop.runtime = rt2

    async def verifier(detection_id, det, stop_m, q):
        from hive_agent.skills.find_object import verify
        return await verify(rt2, rt2.limits, q, detection_id, det, stop_m)
    loop.verifier = verifier
    return loop, rt2, log


def test_the_model_sees_the_latest_scene_once_labelled_a_description_not_a_measurement():
    sim = Sim(BOUNDS, objects=[{"label": "box", "colour": "red", "xy": (1.5, 0.2)}])
    model = ScriptedModel(("look", {}), ("turn", {"deg": 30}), ("give_up", {"reason": "test over"}))
    loop, rt, log = scene_loop(sim, model)
    asyncio.run(loop.run())
    first = json.loads(model.turns[0]["messages"][1]["content"])
    assert first["scene"] is None                        # no look yet
    obs = json.loads(model.turns[1]["messages"][1]["content"])
    scene = obs["scene"]
    assert scene["what"] == f"scene (vision model {MODEL_ID}: a description, not a measurement)"
    assert scene["step"] == 1 and scene["moved_since"] is False
    assert scene["views"] == [{"heading_deg": 0.0, "frame": scene["views"][0]["frame"], "text": f"{WORDS} #1"}]
    assert "scene" not in obs["last"]["result"] and all(WORDS not in h for h in obs["history"])
    assert obs["last"]["result"]["detections"]           # the numbers are still there
    after_turn = json.loads(model.turns[2]["messages"][1]["content"])["scene"]
    assert after_turn["moved_since"] is True and after_turn["step"] == 1
    look_step = steps(log)[0]
    assert look_step["result"]["scene"]["text"] == f"{WORDS} #1"   # the attempt log (the console) keeps the words
    system = model.turns[0]["messages"][0]["content"]
    assert "'scene' is a vision model's description" in system and "not a measurement" in system


def test_a_scan_gives_one_view_per_heading():
    sim = Sim(BOUNDS, walls=[WALL], objects=[RED])
    model = ScriptedModel(("scan", {"step_deg": 60}), ("give_up", {"reason": "test over"}))
    loop, rt, log = scene_loop(sim, model)
    asyncio.run(loop.run())
    scan = steps(log)[0]["result"]
    assert "refused" not in scan and scan["looks"] == 6
    assert [v["text"] for v in scan["scenes"]] == [f"{WORDS} #{i}" for i in range(1, scan["looks"] + 1)]
    views = json.loads(model.turns[1]["messages"][1]["content"])["scene"]["views"]
    assert [v["heading_deg"] for v in views] == [h["heading_deg"] for h in scan["headings"]]
    assert "scenes" not in json.loads(model.turns[1]["messages"][1]["content"])["last"]["result"]


def test_without_a_vision_model_the_scene_says_why_in_a_few_words():
    sim = Sim(BOUNDS, objects=[{"label": "box", "colour": "red", "xy": (1.5, 0.2)}])
    model = ScriptedModel(("look", {}), ("give_up", {"reason": "test over"}))
    loop, rt, log = make_loop(sim, model)                # the plain sim: no scene_model in its state
    asyncio.run(loop.run())
    assert json.loads(model.turns[1]["messages"][1]["content"])["scene"] == {
        "absent": "the perception node runs no vision model", "step": 1}


def test_the_tools_say_the_scene_is_a_hint():
    look_tool = next(t for t in tool_list() if t["name"] == "look")
    assert "scene" in look_tool["description"] and "not a measurement" in look_tool["description"]


# ------------------------------------------------------------------ nothing that decides reads it


def test_the_fallback_makes_the_same_calls_with_and_without_scenes():
    runs = []
    for with_scene in (False, True):
        sim = Sim(BOUNDS, walls=[WALL], objects=[RED])
        loop, rt, log = (scene_loop if with_scene else make_loop)(sim, model=None)
        res = asyncio.run(loop.run())
        runs.append((res.status, [(e["tool"], e["args"]) for e in steps(log)], rt.moves))
    assert runs[0] == runs[1] and runs[0][0] == agent_loop.FOUND


def test_safety_refuses_the_same_drive_whatever_the_scene_says():
    lim = limits()
    blocked = snapshot(clear_m=0.05)
    plain, hinted = World(cell_m=lim.cell_m), World(cell_m=lim.cell_m)
    for w in (plain, hinted):
        w.at(Pose(0.0, 0.0, 0.0), 0)
    hinted.described([{"model": MODEL_ID, "text": "ahead: open floor, far. nothing in front."}], 0)
    calls = [("drive", {"m": 0.5}), ("explore", {"heading_deg": 0.0, "max_m": 1.0}), ("turn", {"deg": 90.0})]
    verdicts = []
    for name, args in calls:
        a = safety.check(name, args, tool_list(lim), blocked, plain, lim, 1.0, query="red box")
        b = safety.check(name, args, tool_list(lim), blocked, hinted, lim, 1.0, query="red box")
        assert (None if a is None else a.as_dict()) == (None if b is None else b.as_dict()), name
        verdicts.append(a)
    assert verdicts[0] is not None                       # the forward drive into 5 cm is refused either way


def test_a_scene_that_names_the_object_does_not_make_it_found():
    """Success is the verifier on a detection of a fresh frame: words saying "a red box on the right" (WORDS) give
    no detection id to finish on while the box is hidden."""
    sim = Sim(BOUNDS, walls=[WALL], objects=[RED])            # the red box hidden behind the wall
    model = ScriptedModel(("look", {}), ("finish", {"detection_id": "d1-0"}), ("give_up", {"reason": "test over"}))
    loop, rt, log = scene_loop(sim, model)
    res = asyncio.run(loop.run())
    assert "red box" in json.loads(model.turns[1]["messages"][1]["content"])["scene"]["views"][0]["text"]
    assert res.status == agent_loop.NOT_FOUND and not steps(log)[1]["result"].get("verified")


def test_world_scene_updates_are_new_objects():
    w = World(cell_m=0.25)
    w.described([{"text": "a"}], 3)
    before = w.scene
    w.moved()
    assert before["moved_since"] is False and w.scene["moved_since"] is True and w.scene is not before
    assert copy.deepcopy(w.scene)["views"] == [{"text": "a"}]
