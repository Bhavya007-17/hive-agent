"""The core pieces map_area stands on (A7), refusals first: run_primitive's save_map (one named AgenticROS
mission, the map under the attempt's run directory, anything but a clean save is MAP_NOT_SAVED) and timed_move
(the cmd guard's timed input with the instance's seq source; RecordingClient logs the publish), and the
SkillContext's cancel finalizer hook."""
import asyncio
import dataclasses
import json
from pathlib import Path

import pytest

from agent_stubs import FakeClient
from hive_agent.act import agenticros as ar
from hive_agent.act.agenticros import COMMAND_EXPIRED, AgenticRosError, MissionResult
from hive_agent.body import load_body
from hive_agent.core.skills import SkillContext
from hive_agent.skills import base
from hive_agent.skills import step_plan as sp

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def lidar():
    return load_body(REPO / "robots", "lidar_01", "laptop")


def saved(status="ok", step_status="ok", outputs=None):
    outputs = {"success": True, "result": 0} if outputs is None else outputs
    return MissionResult(status=status, summary="FAKE", steps=({"id": "save", "capability": "save_map",
                                                                 "status": step_status, "outputs": outputs},), raw={})


class MapCar(FakeClient):
    """FakeClient that answers save_map missions (and writes nothing: the files are the test's)."""

    def __init__(self, *answers):
        super().__init__()
        self.answers, self.missions = list(answers), []

    async def mission(self, steps, *, name=None, timeout_s=None, mission_id=None):
        self.missions.append({"steps": steps, "name": name, "timeout_s": timeout_s, "mission_id": mission_id})
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        sent = steps[0]["id"]
        return mission_id, dataclasses.replace(answer, steps=tuple({**s, "id": sent} for s in answer.steps))


def make_run(lidar, tmp_path, car, seq=None):
    env = base.SkillEnv(robot_id="lidar_01", body=lidar, profile="laptop", root=tmp_path)
    log = base.AttemptLog(tmp_path / "attempt.jsonl")
    ctx = SkillContext(progress=lambda f: None, client=car, attempt_id="1.t1.a1-test", run_id="run-test",
                       next_seq=seq)
    return base.Run(env, {}, "1.t1.a1-test", "run-test", None, log, base.RecordingClient(car, log), ctx=ctx)


def logged(tmp_path):
    return [json.loads(line) for line in (tmp_path / "attempt.jsonl").read_text().splitlines()]


# ------------------------------------------------------------------ save_map


@pytest.mark.parametrize("answer", [
    saved(outputs={"success": True, "result": 1}),            # map_saver's RESULT_UNDEFINED_FAILURE
    saved(outputs={"success": False, "result": 0}),
    saved(outputs={"success": True, "result": True}),         # a bool is not the int 0
    saved(outputs={"success": True}),
    saved(step_status="error"),
    saved(status="cancelled"),
])
def test_a_save_map_that_is_not_a_clean_save_is_map_not_saved(lidar, tmp_path, answer):
    run = make_run(lidar, tmp_path, MapCar(answer))
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(run, sp.Step(id="save", primitive="save_map", args={"name": "map_1"})))
    assert err.value.code == base.MAP_NOT_SAVED and err.value.step == "save"


def test_a_save_map_mission_timeout_is_command_expired(lidar, tmp_path):
    run = make_run(lidar, tmp_path, MapCar(AgenticRosError(COMMAND_EXPIRED, "run_mission", "timed out")))
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(run, sp.Step(id="save", primitive="save_map", args={"name": "map_1"})))
    assert err.value.code == COMMAND_EXPIRED


def test_save_map_writes_under_the_attempts_run_directory(lidar, tmp_path):
    car = MapCar(saved())
    run = make_run(lidar, tmp_path, car)
    out = asyncio.run(base.run_primitive(run, sp.Step(id="save", primitive="save_map", args={"name": "map_1"})))
    where = tmp_path / "runs" / "run-test" / "1.t1.a1-test_maps"
    assert out == {"name": str(where / "map_1")} and where.is_dir()
    (sent,) = car.missions
    assert sent["timeout_s"] == base.SAVE_MAP_TIMEOUT_S and sent["mission_id"].startswith("hive_")
    assert sent["steps"] == [{"id": "save", "capability": "save_map",
                              "inputs": {"request": {"name": {"data": str(where / "map_1")}}}}]
    assert [(e["tool"], e["ok"]) for e in logged(tmp_path) if e.get("kind") == "mcp"] == [("run_mission", True)]


# ------------------------------------------------------------------ timed_move


def test_timed_move_outside_the_guards_input_is_refused_before_anything_is_sent(lidar, tmp_path):
    car = FakeClient()
    run = make_run(lidar, tmp_path, car, seq=iter(range(7, 100)).__next__)
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(run, sp.Step(id="back", primitive="timed_move",
                                                    args={"v": -0.1, "w": 0.0, "duration_s": 3.5})))
    assert err.value.code == "skill_error" and car.calls == []


def test_timed_move_publishes_the_guards_timed_input_with_the_shared_seq(lidar, tmp_path):
    car = FakeClient()
    run = make_run(lidar, tmp_path, car, seq=iter(range(7, 100)).__next__)
    out = asyncio.run(base.run_primitive(run, sp.Step(id="back", primitive="timed_move",
                                                      args={"v": -0.1, "w": 0.0, "duration_s": 0.2})))
    assert out is True
    assert car.calls == [("publish", ar.GUARD_TIMED_TOPIC, {"v": -0.1, "w": 0.0, "duration_s": 0.2, "seq": 7})]
    (entry,) = [e for e in logged(tmp_path) if e.get("kind") == "mcp"]
    assert (entry["tool"], entry["ok"], entry["args"]["topic"]) == ("ros2_publish", True, ar.GUARD_TIMED_TOPIC)


def test_a_publish_without_a_car_is_service_unavailable(lidar, tmp_path):
    run = make_run(lidar, tmp_path, None)
    with pytest.raises(base.StepFailure) as err:
        asyncio.run(base.run_primitive(run, sp.Step(id="back", primitive="timed_move",
                                                    args={"v": -0.1, "w": 0.0, "duration_s": 0.2})))
    assert err.value.code == "SERVICE_UNAVAILABLE"


# ------------------------------------------------------------------ the context


def test_a_context_has_no_finalizer_and_its_own_seq_by_default():
    ctx = SkillContext(progress=lambda f: None)
    assert ctx.on_interrupt is None
    a, b = ctx.next_seq(), ctx.next_seq()
    assert isinstance(a, int) and b > a >= 1
