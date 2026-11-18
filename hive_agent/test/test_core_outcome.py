"""Terminal outcomes: fake_fleet's result shapes, the ROS terminal call, interruptions before and after a
possible effect, exceptions, and the conformance skill. Pure / asyncio only: no ROS, no MCP."""
import asyncio
import json

import pytest

from hive_agent.act.agenticros import COMMAND_EXPIRED, SERVICE_UNAVAILABLE, AgenticRosError
from hive_agent.core import outcome as oc
from hive_agent.core.skills import CONFORMANCE_SKILL, SkillContext, conformance_hold, conformance_params_problem

DIGEST = "ab" * 32


# ------------------------------------------------------------------------------ result fields


def test_result_fields_match_fake_fleet_defaults():
    fields = oc.result_fields(oc.Outcome("succeeded"), DIGEST)
    assert fields["status"] == "succeeded"
    assert json.loads(fields["result_json"]) == {"body_digest": DIGEST}
    assert (fields["error_code"], fields["error_message"]) == ("", "")
    assert json.loads(fields["observations_json"]) == []
    assert fields["energy_used_pct"] == 0.0 and isinstance(fields["energy_used_pct"], float)


def test_result_fields_carry_error_and_result():
    out = oc.Outcome("failed", result={"x": 1}, error={"code": "c", "message": "m"})
    fields = oc.result_fields(out, DIGEST)
    assert json.loads(fields["result_json"]) == {"x": 1, "body_digest": DIGEST}
    assert (fields["error_code"], fields["error_message"]) == ("c", "m")


def test_outcome_refuses_a_status_outside_hive():
    with pytest.raises(ValueError):
        oc.Outcome("rejected")
    with pytest.raises(ValueError):
        oc.Outcome("done")


@pytest.mark.parametrize("status, cancel_requested, call", [
    ("succeeded", False, "succeed"), ("succeeded", True, "succeed"),
    ("canceled", True, "canceled"), ("canceled", False, "abort"),
    ("failed", False, "abort"), ("failed", True, "abort"), ("uncertain", False, "abort"),
])
def test_terminal_call(status, cancel_requested, call):
    assert oc.terminal_call(status, cancel_requested) == call


# ------------------------------------------------------------------------------ interruptions


def test_cancel_before_an_effect_is_canceled_without_effect():
    out = oc.interrupted("cancel", effect_possible=False)
    assert (out.status, out.result, out.error) == ("canceled", {"effect_committed": False}, None)


def test_reset_before_an_effect_is_fake_fleets_reset_shape():
    out = oc.interrupted("reset", effect_possible=False)
    assert out.status == "canceled"
    assert out.error == {"code": "reset", "message": "coordinated reset"}
    assert out.result == {"effect_committed": False}


def test_timeout_before_an_effect_is_failed_command_expired():
    out = oc.interrupted("timeout", effect_possible=False)
    assert (out.status, out.error["code"]) == ("failed", COMMAND_EXPIRED)
    assert out.result == {"effect_committed": False}


def test_exit_before_an_effect_is_failed_service_unavailable():
    out = oc.interrupted("exit", effect_possible=False)
    assert (out.status, out.error["code"]) == ("failed", SERVICE_UNAVAILABLE)


@pytest.mark.parametrize("reason", ["cancel", "reset", "timeout", "exit"])
def test_any_interruption_after_a_possible_effect_is_uncertain(reason):
    out = oc.interrupted(reason, effect_possible=True)
    assert out.status == "uncertain"
    assert "effect_committed" not in out.result
    assert out.error["code"]


def test_interrupted_refuses_an_unknown_reason():
    with pytest.raises(ValueError):
        oc.interrupted("nap", effect_possible=False)


def test_exceptions_map_to_codes():
    out = oc.from_exception(AgenticRosError(COMMAND_EXPIRED, "ros2_estop", "late"), effect_possible=False)
    assert (out.status, out.error["code"]) == ("failed", COMMAND_EXPIRED)
    out = oc.from_exception(RuntimeError("boom"), effect_possible=False)
    assert (out.status, out.error["code"]) == ("failed", "skill_error")
    out = oc.from_exception(RuntimeError("boom"), effect_possible=True)
    assert out.status == "uncertain"


def test_with_safety_stop_records_the_stop():
    out = oc.with_safety_stop(oc.interrupted("cancel", effect_possible=False), "sent")
    assert out.result == {"effect_committed": False, "safety_stop": "sent"}


# ------------------------------------------------------------------------------ conformance


def test_conformance_params():
    assert conformance_params_problem({"mode": "hang", "seconds": 1}) is None
    assert conformance_params_problem({"mode": "succeed", "seconds": 600}) is None
    assert "mode" in conformance_params_problem({"mode": "x", "seconds": 1})


def run_skill(params, *, cancel_after=None):
    progress = []

    async def main():
        ctx = SkillContext(progress=progress.append)
        task = asyncio.ensure_future(conformance_hold(ctx, params))
        if cancel_after is not None:
            await asyncio.sleep(cancel_after)
            ctx.cancel_event.set()
            task.cancel()
        try:
            return await task, ctx
        except asyncio.CancelledError:
            return "cancelled", ctx

    out, ctx = asyncio.run(main())
    return out, ctx, progress


def test_conformance_succeed_reports_progress_and_no_effect():
    out, ctx, progress = run_skill({"mode": "succeed", "seconds": 0.08})
    assert out.status == "succeeded" and out.result == {"mode": "succeed", "held_s": 0.08}
    assert progress == [0.25, 0.5, 0.75]
    assert ctx.effect_possible is False


def test_conformance_fail():
    out, _, _ = run_skill({"mode": "fail", "seconds": 0.04})
    assert out.status == "failed" and out.error["code"] == "conformance_fail"


def test_conformance_hang_ends_only_when_cancelled():
    out, ctx, progress = run_skill({"mode": "hang", "seconds": 0.01}, cancel_after=0.2)
    assert out == "cancelled" and progress == [] and ctx.effect_possible is False


def test_conformance_skill_name():
    assert CONFORMANCE_SKILL == "conformance_hold"
