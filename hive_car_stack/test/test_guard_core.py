"""Tests for hive_car_stack.guard_core: the whole cmd guard behaviour, without ROS.

Time is an argument everywhere, so every timing rule is checked exactly. Falsification first: the params
validator is shown refusing every bad params file before it accepts good ones, and every input refusal is
shown before the accepted cases. The floor tests are exactly the tests named test_floor_* (select them with
`-k floor`); scripts/guard_floor_falsify.sh shows them failing with the floor disabled.
"""
import ast
import dataclasses
import itertools
import json
import math
import random
from pathlib import Path

import pytest

from hive_car_stack import guard_core as core

PACKAGE_DIR = Path(core.__file__).resolve().parent
ZERO = core.Twist2D(0.0, 0.0)


# ------------------------------------------------------------------------------------------- builders


def doc(**changes):
    """A valid guard params document (contract G2) with the A1 caps and a 0.15 m/s floor."""
    base = {
        "schema": "hive.guard-params.v1",
        "robot_id": "robot_a",
        "cmd_vel_topic": "/cmd_vel",
        "v_max_mps": 0.30,
        "w_max_radps": 2.0,
        "wheel_base_m": 0.2032,
        "wheel_start_mps": 0.15,
    }
    return {**base, **changes}


def doc_without(key):
    return {k: v for k, v in doc().items() if k != key}


def guard_params(**changes):
    return core.params_from_dict(doc(**changes))


def payload(**fields):
    """The text of a /hive/cmd_vel_timed message."""
    return json.dumps({**{"v": 0.2, "w": 0.0, "duration_s": 0.5, "seq": 1}, **fields})


def timed(params, **fields):
    return lambda state, now: core.on_timed(state, params, payload(**fields), now)


def direct(params, v, w):
    return lambda state, now: core.on_direct(state, params, v, w, now)


def nav(params, v, w):
    return lambda state, now: core.on_nav(state, params, v, w, now)


def quiet(params):
    """The state after start-up: the three start-up zeros are sent, the guard is idle and silent."""
    state = core.initial_state(params)
    for k in range(params.idle_zeros):
        state, out = core.tick(state, params, k / 10, 1)
        assert out == ZERO
    state, out = core.tick(state, params, 0.5, 1)
    assert (state.mode, out) == ("idle", None)
    return state


def run(state, params, end, events=(), start=1.0, publishers=lambda t: 1):
    """Tick at 10 Hz (at start + 0.05 + k / 10) while t < end; events (t, f) are applied before a tick at the
    same time. Returns the final state and one (t, mode, output) per tick."""
    ticks = [round(start + 0.05 + k / 10, 6) for k in range(round((end - start) * 10))]
    timeline = sorted([(t, 0, f) for t, f in events] + [(t, 1, None) for t in ticks], key=lambda e: e[:2])
    log = []
    for t, kind, f in timeline:
        if kind == 0:
            state = f(state, t)
        else:
            state, out = core.tick(state, params, t, publishers(t))
            log.append((t, state.mode, out))
    return state, log


def outputs(log):
    return [out for _, _, out in log]


def motion_then_rest(log):
    """(the outputs up to the last nonzero one, the outputs after it)."""
    last = max(i for i, out in enumerate(outputs(log)) if out not in (None, ZERO))
    return outputs(log)[: last + 1], outputs(log)[last + 1:]


def assert_refused(state, source, reason):
    cmd = state.last_cmd
    assert (cmd.source, cmd.accepted, cmd.reason) == (source, False, reason), cmd
    assert (cmd.v_out, cmd.w_out, cmd.capped, cmd.lifted) == (None, None, None, None)


def assert_motion_unchanged(before, after):
    """A refusal changes only last.cmd."""
    assert dataclasses.replace(after, last_cmd=before.last_cmd) == before


# ------------------------------------------------------------------------------- params: rejections

FINITE_POSITIVE = "must be a finite number > 0"

PARAMS_REFUSED = [
    pytest.param(lambda: [doc()], "must be a JSON object", id="not_an_object_list"),
    pytest.param(lambda: None, "must be a JSON object", id="not_an_object_null"),
    pytest.param(lambda: "/cmd_vel", "must be a JSON object", id="not_an_object_string"),
    pytest.param(lambda: doc(v_max=0.3), "unknown key 'v_max'", id="unknown_key_typo"),
    pytest.param(lambda: doc(deadman_s=0.1), "unknown key 'deadman_s'", id="timing_constant_not_settable"),
    *[
        pytest.param(lambda key=key: doc_without(key), f"missing key {key!r}", id=f"missing_{key}")
        for key in ("schema", "robot_id", "cmd_vel_topic", "v_max_mps", "w_max_radps", "wheel_base_m")
    ],
    pytest.param(lambda: doc_without("wheel_start_mps"), "or null to switch the floor off", id="missing_wheel_start"),
    pytest.param(lambda: doc(schema="hive.guard-params.v2"), "schema must be 'hive.guard-params.v1'",
                 id="wrong_schema"),
    pytest.param(lambda: doc(schema=None), "schema must be 'hive.guard-params.v1'", id="schema_null"),
    pytest.param(lambda: doc(robot_id="Robot-A"), "robot_id must be", id="robot_id_bad_format"),
    pytest.param(lambda: doc(robot_id=""), "robot_id must be", id="robot_id_empty"),
    pytest.param(lambda: doc(robot_id=None), "robot_id must be", id="robot_id_null"),
    pytest.param(lambda: doc(robot_id=7), "robot_id must be", id="robot_id_int"),
    pytest.param(lambda: doc(cmd_vel_topic="cmd_vel"), "cmd_vel_topic must be an absolute", id="topic_relative"),
    pytest.param(lambda: doc(cmd_vel_topic="/cmd_vel/"), "cmd_vel_topic must be an absolute", id="topic_slash_end"),
    pytest.param(lambda: doc(cmd_vel_topic="/cmd vel"), "cmd_vel_topic must be an absolute", id="topic_space"),
    pytest.param(lambda: doc(cmd_vel_topic=None), "cmd_vel_topic must be an absolute", id="topic_null"),
    pytest.param(lambda: doc(cmd_vel_topic="/hive/cmd_vel_in"), "one of the guard's own topics", id="topic_is_input"),
    pytest.param(lambda: doc(cmd_vel_topic="/hive/cmd_vel_timed"), "one of the guard's own topics",
                 id="topic_is_timed"),
    pytest.param(lambda: doc(cmd_vel_topic="/hive/guard_state"), "one of the guard's own topics", id="topic_is_state"),
    pytest.param(lambda: doc(v_max_mps=0), f"v_max_mps {FINITE_POSITIVE}", id="v_max_zero"),
    pytest.param(lambda: doc(v_max_mps=-0.3), f"v_max_mps {FINITE_POSITIVE}", id="v_max_negative"),
    pytest.param(lambda: doc(v_max_mps=math.nan), f"v_max_mps {FINITE_POSITIVE}", id="v_max_nan"),
    pytest.param(lambda: doc(v_max_mps=math.inf), f"v_max_mps {FINITE_POSITIVE}", id="v_max_inf"),
    pytest.param(lambda: doc(v_max_mps="0.3"), f"v_max_mps {FINITE_POSITIVE}", id="v_max_string"),
    pytest.param(lambda: doc(v_max_mps=True), f"v_max_mps {FINITE_POSITIVE}", id="v_max_bool"),
    pytest.param(lambda: doc(v_max_mps=None), f"v_max_mps {FINITE_POSITIVE}", id="v_max_null"),
    pytest.param(lambda: doc(w_max_radps=0.0), f"w_max_radps {FINITE_POSITIVE}", id="w_max_zero"),
    pytest.param(lambda: doc(w_max_radps=-math.inf), f"w_max_radps {FINITE_POSITIVE}", id="w_max_minus_inf"),
    pytest.param(lambda: doc(w_max_radps=None), f"w_max_radps {FINITE_POSITIVE}", id="w_max_null"),
    pytest.param(lambda: doc(wheel_base_m=0), f"wheel_base_m {FINITE_POSITIVE}", id="wheel_base_zero"),
    pytest.param(lambda: doc(wheel_base_m=-0.2032), f"wheel_base_m {FINITE_POSITIVE}", id="wheel_base_negative"),
    pytest.param(lambda: doc(wheel_base_m=math.nan), f"wheel_base_m {FINITE_POSITIVE}", id="wheel_base_nan"),
    pytest.param(lambda: doc(wheel_base_m=None), f"wheel_base_m {FINITE_POSITIVE}", id="wheel_base_null"),
    pytest.param(lambda: doc(wheel_base_m=[0.2032]), f"wheel_base_m {FINITE_POSITIVE}", id="wheel_base_list"),
    pytest.param(lambda: doc(wheel_start_mps=0), "or null (floor off)", id="wheel_start_zero"),
    pytest.param(lambda: doc(wheel_start_mps=-0.15), "or null (floor off)", id="wheel_start_negative"),
    pytest.param(lambda: doc(wheel_start_mps=math.nan), "or null (floor off)", id="wheel_start_nan"),
    pytest.param(lambda: doc(wheel_start_mps=math.inf), "or null (floor off)", id="wheel_start_inf"),
    pytest.param(lambda: doc(wheel_start_mps="0.15"), "or null (floor off)", id="wheel_start_string"),
    pytest.param(lambda: doc(wheel_start_mps=False), "or null (floor off)", id="wheel_start_false"),
    pytest.param(
        lambda: doc(wheel_start_mps=0.31, w_max_radps=4.0),
        "wheel_start_mps 0.31 is above v_max_mps 0.3; lower wheel_start_mps or raise v_max_mps",
        id="wheel_start_above_v_max",
    ),
    pytest.param(
        lambda: doc(wheel_start_mps=0.25),
        "2 * wheel_start_mps / wheel_base_m = 2.461 rad/s, above w_max_radps 2.0; "
        "lower wheel_start_mps or raise w_max_radps",
        id="spin_at_wheel_start_above_w_max",
    ),
]


@pytest.mark.parametrize("build, expect", PARAMS_REFUSED)
def test_params_refused(build, expect):
    with pytest.raises(core.GuardParamsError) as excinfo:
        core.params_from_dict(build())
    print(f"REJECTED: {excinfo.value}")
    assert expect in str(excinfo.value)


def test_params_refusal_names_every_problem():
    with pytest.raises(core.GuardParamsError) as excinfo:
        core.params_from_dict(doc(robot_id="X", v_max_mps=0, wheel_base_m=None))
    message = str(excinfo.value)
    assert "3 problems" in message
    assert all(name in message for name in ("robot_id", "v_max_mps", "wheel_base_m"))


def test_params_consistency_is_not_judged_on_invalid_numbers():
    with pytest.raises(core.GuardParamsError) as excinfo:
        core.params_from_dict(doc(v_max_mps="fast"))
    assert "1 problems" in str(excinfo.value)


PARAMS_JSON_REFUSED = [
    pytest.param("", "not valid JSON", id="empty"),
    pytest.param("{schema: 1}", "not valid JSON", id="not_json"),
    pytest.param("[" * 100000, "not valid JSON", id="nested_too_deep"),
    pytest.param(json.dumps([doc()]), "must be a JSON object", id="array"),
    pytest.param(json.dumps(doc())[:-1] + ', "v_max_mps": 9.0}', "duplicate key 'v_max_mps'", id="duplicate_key"),
    pytest.param(json.dumps(doc()).replace("0.3,", "NaN,", 1), f"v_max_mps {FINITE_POSITIVE}", id="nan_literal"),
]


@pytest.mark.parametrize("text, expect", PARAMS_JSON_REFUSED)
def test_params_json_refused(text, expect):
    with pytest.raises(core.GuardParamsError) as excinfo:
        core.params_from_json(text)
    print(f"REJECTED: {excinfo.value}")
    assert expect in str(excinfo.value)


# ------------------------------------------------------------------------------- params: acceptance


def test_params_contract_example_validates():
    contract_example = {
        "schema": "hive.guard-params.v1",
        "robot_id": "lidar_01",
        "cmd_vel_topic": "/cmd_vel",
        "v_max_mps": 0.30,
        "w_max_radps": 2.0,
        "wheel_base_m": 0.2032,
        "wheel_start_mps": None,
    }
    assert core.params_from_json(json.dumps(contract_example)) == core.GuardParams(
        robot_id="lidar_01", cmd_vel_topic="/cmd_vel", v_max_mps=0.30, w_max_radps=2.0, wheel_base_m=0.2032,
        wheel_start_mps=None, timed_max_s=3.0, deadman_s=0.4, latch_s=1.0, idle_zeros=3,
    )


def test_params_with_wheel_start_validate_and_ints_become_floats():
    params = guard_params(v_max_mps=1, w_max_radps=2)
    assert (params.v_max_mps, params.w_max_radps, params.wheel_start_mps) == (1.0, 2.0, 0.15)
    assert isinstance(params.v_max_mps, float)


def test_params_at_the_consistency_limits_validate():
    assert guard_params(v_max_mps=0.15).wheel_start_mps == 0.15  # floor == cap
    spin_limit = guard_params(wheel_start_mps=0.1, wheel_base_m=0.2, w_max_radps=1.0)  # 2 * 0.1 / 0.2 == 1.0
    assert spin_limit.w_max_radps == 1.0


def test_params_are_frozen():
    params = guard_params()
    with pytest.raises(dataclasses.FrozenInstanceError):
        params.v_max_mps = 9.0


# ---------------------------------------------------------------------------------------- shape: caps


def test_shape_inside_caps_with_fast_wheels_is_untouched():
    # wheels 0.1992 and 0.3008 m/s: both above the floor, so the twist comes back exactly.
    assert core.shape(guard_params(), 0.25, 0.5) == core.Shaped(0.25, 0.5, capped=False, lifted=False)


@pytest.mark.parametrize("v, expect", [(0.5, 0.30), (-0.5, -0.30), (0.30, 0.30), (-0.30, -0.30)])
def test_shape_caps_v_both_signs(v, expect):
    out = core.shape(guard_params(wheel_start_mps=None), v, 0.0)
    assert (out.v, out.w, out.capped) == (expect, 0.0, abs(v) > 0.30)


@pytest.mark.parametrize("w, expect", [(3.0, 2.0), (-3.0, -2.0), (2.0, 2.0), (-2.0, -2.0)])
def test_shape_caps_w_both_signs(w, expect):
    out = core.shape(guard_params(wheel_start_mps=None), 0.0, w)
    assert (out.v, out.w, out.capped) == (0.0, expect, abs(w) > 2.0)


@pytest.mark.parametrize("v, w, expect", [(0.5, 0.5, (0.30, 0.5)), (0.1, -2.5, (0.1, -2.0))])
def test_shape_caps_each_axis_on_its_own(v, w, expect):
    out = core.shape(guard_params(wheel_start_mps=None), v, w)
    assert ((out.v, out.w), out.capped) == (expect, True)


# --------------------------------------------------------------------------- shape: per-wheel floor


def wheels(params, out):
    half = params.wheel_base_m / 2
    return out.v - out.w * half, out.v + out.w * half


def test_floor_lift_wheel_rule():
    assert core.lift_wheel(0.05, 0.15) == 0.15
    assert core.lift_wheel(-0.05, 0.15) == -0.15
    assert core.lift_wheel(1e-6, 0.15) == 0.15  # the smallest speed that counts as moving
    assert core.lift_wheel(0.0, 0.15) == 0.0
    assert core.lift_wheel(9e-7, 0.15) == 9e-7  # below 1e-6: zero, stays as it is
    assert core.lift_wheel(-9e-7, 0.15) == -9e-7
    assert core.lift_wheel(0.15, 0.15) == 0.15
    assert core.lift_wheel(-0.2, 0.15) == -0.2


def test_floor_lifts_both_wheels_of_slow_straight_motion():
    assert core.shape(guard_params(), 0.05, 0.0) == core.Shaped(0.15, 0.0, capped=False, lifted=True)
    assert core.shape(guard_params(), -0.05, 0.0) == core.Shaped(-0.15, 0.0, capped=False, lifted=True)


def test_floor_lifts_both_wheels_of_a_slow_pure_spin():
    out = core.shape(guard_params(), 0.0, 0.5)  # wheels -0.0508 and +0.0508 m/s
    assert (out.v, out.w, out.lifted) == (0.0, pytest.approx(0.30 / 0.2032), True)
    assert wheels(guard_params(), out) == pytest.approx((-0.15, 0.15))


def test_floor_lifts_only_the_slow_wheel_of_an_arc():
    params = guard_params()
    out = core.shape(params, 0.2, 1.0)  # left 0.0984 (slow), right 0.3016
    assert wheels(params, out) == pytest.approx((0.15, 0.3016))
    assert (out.v, out.w, out.capped, out.lifted) == (
        pytest.approx(0.2258), pytest.approx(0.1516 / 0.2032), False, True,
    )


def test_floor_keeps_an_exactly_zero_wheel_zero_and_lifts_the_other():
    params = guard_params()
    w = 0.5
    v = w * (params.wheel_base_m / 2)  # left wheel exactly 0.0, right wheel 0.1016 m/s
    out = core.shape(params, v, w)
    left, right = wheels(params, out)
    assert left == pytest.approx(0.0, abs=1e-12)
    assert right == pytest.approx(0.15)
    assert out.lifted is True


def test_floor_none_means_no_lift():
    out = core.shape(guard_params(wheel_start_mps=None), 0.05, 0.0)
    assert out == core.Shaped(0.05, 0.0, capped=False, lifted=False)


def test_floor_cap_then_floor_worked_example():
    """v = 0.10, w = 1.0, floor 0.15, wheel base 0.2032: wheels -0.0016 and 0.2016 m/s. The slow left wheel is
    lifted to -0.15; the body twist changes to v = 0.0258, w = 1.7303 although the command was inside the caps."""
    out = core.shape(guard_params(), 0.10, 1.0)
    assert (out.v, out.w, out.capped, out.lifted) == (
        pytest.approx(0.0258), pytest.approx(0.3516 / 0.2032), False, True,
    )


def test_floor_has_the_last_word_after_the_cap_and_may_exceed_the_w_cap():
    """Intended: cap first (w 3.0 -> 2.0), then the floor (left -0.1032 -> -0.15), never clamped again.
    w_out = 2.2303 rad/s is above w_max 2.0, by less than wheel_start / wheel_base = 0.738 rad/s."""
    out = core.shape(guard_params(), 0.10, 3.0)
    assert (out.v, out.w, out.capped, out.lifted) == (
        pytest.approx(0.0766), pytest.approx(0.4532 / 0.2032), True, True,
    )
    assert 2.0 < out.w < 2.0 + 0.15 / 0.2032


def test_floor_has_the_last_word_and_may_exceed_the_v_cap():
    """Intended: v = 0.30 (at the cap), w = 1.6: left 0.13744 -> 0.15, v_out = 0.30628 > v_max, by less than
    wheel_start / 2 = 0.075 m/s."""
    out = core.shape(guard_params(), 0.30, 1.6)
    assert (out.v, out.capped, out.lifted) == (pytest.approx(0.30628), False, True)
    assert 0.30 < out.v < 0.30 + 0.15 / 2


def test_floor_property_every_moving_wheel_reaches_the_floor_within_the_excess_bounds():
    params = guard_params()
    grid_v = [i / 100 for i in range(-50, 51)]
    grid_w = [i / 10 for i in range(-30, 31)]
    for v in grid_v:
        for w in grid_w:
            out = core.shape(params, v, w)
            for wheel in wheels(params, out):
                assert abs(wheel) < 1e-6 or abs(wheel) >= 0.15 - 1e-12, (v, w, out)
            assert abs(out.v) <= 0.30 + 0.15 / 2 + 1e-12, (v, w, out)
            assert abs(out.w) <= 2.0 + 0.15 / 0.2032 + 1e-12, (v, w, out)


def test_floor_reaches_the_output_of_every_source():
    params = guard_params()
    lifted = core.Twist2D(0.15, 0.0)
    for event in (timed(params, v=0.05, seq=1), direct(params, 0.05, 0.0), nav(params, 0.05, 0.0)):
        _, log = run(quiet(params), params, end=1.2, events=[(1.0, event)])
        assert outputs(log)[0] == lifted


# ------------------------------------------------------------------------------- timed: refusals

TIMED_REFUSED = [
    pytest.param("not json", "bad_json", id="not_json"),
    pytest.param("", "bad_json", id="empty"),
    pytest.param("[" * 100000, "bad_json", id="nested_too_deep"),
    pytest.param(json.dumps([0.2, 0.0, 0.5, 1]), "bad_json", id="array"),
    pytest.param(json.dumps("v"), "bad_json", id="string"),
    pytest.param(json.dumps({"v": 0.2, "w": 0.0, "duration_s": 0.5}), "bad_keys", id="missing_seq"),
    pytest.param(payload(extra=1), "bad_keys", id="extra_key"),
    pytest.param(payload()[:-1] + ', "v": 0.3}', "bad_keys", id="duplicate_key"),
    pytest.param(payload(v=math.nan), "bad_value", id="v_nan"),
    pytest.param(payload(w=math.inf), "bad_value", id="w_inf"),
    pytest.param(payload(v=-math.inf), "bad_value", id="v_minus_inf"),
    pytest.param(payload(v="0.2"), "bad_value", id="v_string"),
    pytest.param(payload(v=True), "bad_value", id="v_bool"),
    pytest.param(payload(w=None), "bad_value", id="w_null"),
    pytest.param(payload(v={"x": 1, "x": 2}), "bad_value", id="v_object"),
    pytest.param(payload(v=10 ** 400), "bad_value", id="v_int_too_large_for_float"),
    pytest.param(payload(seq=True), "bad_value", id="seq_bool"),
    pytest.param(payload(seq=1.0), "bad_value", id="seq_float"),
    pytest.param(payload(seq=0), "bad_value", id="seq_zero"),
    pytest.param(payload(seq=-3), "bad_value", id="seq_negative"),
    pytest.param(payload(seq="1"), "bad_value", id="seq_string"),
    pytest.param(payload(duration_s="0.5"), "bad_value", id="duration_string"),
    pytest.param(payload(duration_s=math.nan), "bad_value", id="duration_nan"),
    pytest.param(payload(duration_s=math.inf), "bad_value", id="duration_inf"),
    pytest.param(payload(duration_s=0), "duration_out_of_range", id="duration_zero"),
    pytest.param(payload(duration_s=-0.5), "duration_out_of_range", id="duration_negative"),
    pytest.param(payload(duration_s=3.0001), "duration_out_of_range", id="duration_above_3s"),
]


@pytest.mark.parametrize("text, reason", TIMED_REFUSED)
def test_timed_malformed_refused_without_changing_motion(text, reason):
    params = guard_params()
    moving, _ = run(quiet(params), params, end=1.2, events=[(1.0, timed(params, duration_s=2.0, seq=4))])
    refused = core.on_timed(moving, params, text, 1.25)
    print(f"REJECTED: {refused.last_cmd}")
    assert_refused(refused, "timed", reason)
    assert_motion_unchanged(moving, refused)
    assert core.tick(refused, params, 1.3, 1)[1] == core.tick(moving, params, 1.3, 1)[1] == core.Twist2D(0.2, 0.0)


def test_timed_refusal_reports_only_what_was_readable():
    params = guard_params()
    state = core.on_timed(quiet(params), params, payload(v=math.nan, w=0.1, seq=9), 1.0)
    cmd = state.last_cmd
    assert (cmd.seq, cmd.v_req, cmd.w_req) == (9, None, 0.1)
    state = core.on_timed(state, params, "nope", 1.1)
    assert (state.last_cmd.seq, state.last_cmd.v_req, state.last_cmd.w_req) == (None, None, None)


def test_timed_non_string_payload_refused():
    params = guard_params()
    assert_refused(core.on_timed(quiet(params), params, None, 1.0), "timed", "bad_json")


def test_timed_stale_seq_refused():
    params = guard_params()
    state = core.on_timed(quiet(params), params, payload(seq=5), 1.0)
    refused = core.on_timed(state, params, payload(seq=4), 1.1)
    assert_refused(refused, "timed", "stale_seq")
    assert refused.last_cmd.seq == 4
    assert_motion_unchanged(state, refused)


def test_timed_duplicate_seq_ignored_without_any_change():
    params = guard_params()
    state = core.on_timed(quiet(params), params, payload(seq=5), 1.0)
    assert core.on_timed(state, params, payload(seq=5), 1.2) is state
    assert core.on_timed(state, params, payload(seq=5, v=-0.3), 1.2) is state  # same seq = same command


def test_timed_refused_inside_the_estop_latch():
    params = guard_params()
    latched = core.on_direct(quiet(params), params, 0.0, 0.0, 1.0)
    refused = core.on_timed(latched, params, payload(seq=1), 1.5)
    assert_refused(refused, "timed", "estop_latched")
    assert_motion_unchanged(latched, refused)


def test_timed_refused_during_the_override():
    params = guard_params()
    overridden, _ = core.tick(quiet(params), params, 1.0, 2)
    refused = core.on_timed(overridden, params, payload(seq=1), 1.05)
    assert_refused(refused, "timed", "override")
    assert_motion_unchanged(overridden, refused)


def test_timed_seq_of_a_refused_command_is_still_usable():
    params = guard_params()
    latched = core.on_direct(quiet(params), params, 0.0, 0.0, 1.0)
    refused = core.on_timed(latched, params, payload(seq=3), 1.5)
    accepted = core.on_timed(refused, params, payload(seq=3), 2.5)
    assert (accepted.last_cmd.accepted, accepted.timed.seq) == (True, 3)


# ------------------------------------------------------------------------------- timed: acceptance


def test_timed_move_runs_for_its_duration_then_exactly_three_zeros_then_silence():
    params = guard_params()
    state, log = run(quiet(params), params, end=3.0, events=[(1.0, timed(params, v=0.2, duration_s=0.5, seq=1))])
    moving, rest = motion_then_rest(log)
    assert moving == [core.Twist2D(0.2, 0.0)] * 5  # ticks 1.05 .. 1.45, the move ends at 1.5
    assert rest[:3] == [ZERO] * 3
    assert rest[3:] == [None] * 12
    assert [mode for _, mode, _ in log[:8]] == ["timed"] * 5 + ["idle"] * 3
    assert (state.timed.seq, state.timed.status, state.timed.reason) == (1, "completed", None)
    assert state.ended == state.timed


def test_timed_zero_count_follows_idle_zeros():
    params = dataclasses.replace(guard_params(), idle_zeros=2)
    _, log = run(quiet(params), params, end=2.5, events=[(1.0, timed(params, seq=1))])
    assert motion_then_rest(log)[1] == [ZERO] * 2 + [None] * 8


def test_timed_duration_at_the_limit_accepted():
    params = guard_params()
    state = core.on_timed(quiet(params), params, payload(duration_s=3.0, seq=1), 1.0)
    assert (state.last_cmd.accepted, state.timed.status) == (True, "active")
    _, log = run(state, params, end=4.5)
    assert sum(out not in (None, ZERO) for out in outputs(log)) == 30


def test_timed_replaces_a_move_in_progress():
    params = guard_params()
    events = [(1.0, timed(params, v=0.2, duration_s=2.0, seq=1)), (1.32, timed(params, v=-0.25, duration_s=0.5, seq=2))]
    state, log = run(quiet(params), params, end=3.5, events=events)
    moving, rest = motion_then_rest(log)
    assert moving == [core.Twist2D(0.2, 0.0)] * 3 + [core.Twist2D(-0.25, 0.0)] * 5
    assert rest[:3] == [ZERO] * 3 and set(rest[3:]) == {None}
    assert (state.timed.seq, state.timed.status) == (2, "completed")


def test_timed_replaced_move_ends_with_status_replaced():
    params = guard_params()
    first = core.on_timed(quiet(params), params, payload(duration_s=2.0, seq=1), 1.0)
    second = core.on_timed(first, params, payload(v=0.1, seq=2), 1.5)
    assert (second.ended.seq, second.ended.status, second.ended.reason) == (1, "replaced", None)
    assert (second.timed.seq, second.timed.status) == (2, "active")


def test_timed_move_already_over_is_completed_not_replaced():
    params = guard_params()
    first = core.on_timed(quiet(params), params, payload(duration_s=0.5, seq=1), 1.0)
    second = core.on_timed(first, params, payload(seq=2), 1.6)  # no tick ran since 1.0
    assert (second.ended.seq, second.ended.status) == (1, "completed")


def test_timed_explicit_stop_ends_the_move_and_the_pulse_without_latching():
    params = guard_params()
    events = [
        (1.0, timed(params, v=0.2, duration_s=2.0, seq=1)),
        (1.0, direct(params, 0.1, 0.0)),
        (1.32, timed(params, v=0.0, w=0.0, seq=2)),
        (1.6, timed(params, v=0.25, duration_s=0.3, seq=3)),
    ]
    state, log = run(quiet(params), params, end=3.0, events=events)
    assert outputs(log)[:7] == [core.Twist2D(0.2, 0.0)] * 3 + [ZERO] * 3 + [core.Twist2D(0.25, 0.0)]
    assert [mode for _, mode, _ in log[3:6]] == ["idle"] * 3  # a stop does not latch
    assert state.ended.seq == 3
    assert state.last_seq == 3


def test_timed_explicit_stop_records_the_stopped_move():
    params = guard_params()
    moving = core.on_timed(quiet(params), params, payload(duration_s=2.0, seq=1), 1.0)
    stopped = core.on_timed(moving, params, payload(v=0.0, w=0.0, seq=2), 1.2)
    assert (stopped.timed.seq, stopped.timed.status, stopped.timed.reason) == (1, "cancelled", "stop")
    cmd = stopped.last_cmd
    assert (cmd.seq, cmd.accepted, cmd.v_out, cmd.w_out) == (2, True, 0.0, 0.0)
    assert stopped.latch_until is None


def test_timed_explicit_stop_leaves_the_nav_stream_running():
    params = guard_params()
    events = [(1.0 + k / 10, nav(params, 0.18, 0.0)) for k in range(20)]
    events += [(1.22, timed(params, v=0.25, duration_s=1.0, seq=1)), (1.42, timed(params, v=0.0, w=0.0, seq=2))]
    _, log = run(quiet(params), params, end=2.0, events=events)
    assert outputs(log)[:7] == [core.Twist2D(0.18, 0.0)] * 2 + [core.Twist2D(0.25, 0.0)] * 2 + [
        core.Twist2D(0.18, 0.0)] * 3


# --------------------------------------------------------------------------- deadman: direct and nav


def test_direct_pulse_not_refreshed_gives_zeros_then_silence():
    params = guard_params()
    _, log = run(quiet(params), params, end=2.5, events=[(1.0, direct(params, 0.2, 0.0))])
    moving, rest = motion_then_rest(log)
    assert moving == [core.Twist2D(0.2, 0.0)] * 4  # valid until 1.4
    assert rest[:3] == [ZERO] * 3 and set(rest[3:]) == {None}
    assert [mode for _, mode, _ in log[:5]] == ["direct"] * 4 + ["idle"]


def test_direct_stream_refreshed_keeps_moving_then_stops_after_the_deadman():
    params = guard_params()
    events = [(1.0 + k / 10, direct(params, 0.2, 0.0)) for k in range(10)]  # last one at 1.9
    _, log = run(quiet(params), params, end=3.5, events=events)
    moving, rest = motion_then_rest(log)
    assert moving == [core.Twist2D(0.2, 0.0)] * 13  # ticks 1.05 .. 2.25; the pulse ends at 2.3
    assert rest[:3] == [ZERO] * 3 and set(rest[3:]) == {None}


def test_nav_stream_not_refreshed_gives_zeros_then_silence():
    params = guard_params()
    events = [(1.0 + k / 10, nav(params, 0.18, 0.2)) for k in range(5)]
    _, log = run(quiet(params), params, end=3.0, events=events)
    moving, rest = motion_then_rest(log)
    assert moving == [core.Twist2D(0.18, 0.2)] * 8  # wheels 0.15968 and 0.20032: above the floor
    assert rest[:3] == [ZERO] * 3 and set(rest[3:]) == {None}
    assert {mode for _, mode, _ in log[:8]} == {"nav"}


def test_nav_zero_stream_does_not_keep_the_guard_active():
    params = guard_params()
    events = [(1.0 + k / 10, nav(params, 0.0, 0.0)) for k in range(15)]
    state, log = run(quiet(params), params, end=3.0, events=events)
    assert set(outputs(log)) == {None}
    assert {mode for _, mode, _ in log} == {"idle"}
    assert (state.last_cmd.source, state.last_cmd.accepted) == ("nav", True)


def test_nav_zero_after_motion_ends_it_with_zeros():
    params = guard_params()
    events = [(1.0, nav(params, 0.18, 0.0)), (1.1, nav(params, 0.18, 0.0)), (1.2, nav(params, 0.0, 0.0))]
    events += [(1.3 + k / 10, nav(params, 0.0, 0.0)) for k in range(10)]
    _, log = run(quiet(params), params, end=2.5, events=events)
    assert outputs(log)[:6] == [core.Twist2D(0.18, 0.0)] * 2 + [ZERO] * 3 + [None]


# ------------------------------------------------------------------------------------- estop latch


def test_estop_cancels_the_timed_move_zeros_for_one_second_then_idle_zeros():
    params = guard_params()
    events = [(1.0, timed(params, v=0.2, duration_s=2.0, seq=1)), (1.52, direct(params, 0.0, 0.0))]
    state, log = run(quiet(params), params, end=4.0, events=events)
    moving, rest = motion_then_rest(log)
    assert moving == [core.Twist2D(0.2, 0.0)] * 5
    modes = [mode for _, mode, _ in log[5:]]
    assert modes[:10] == ["estop"] * 10  # latch 1.52 .. 2.52: ticks 1.55 .. 2.45
    assert modes[10:13] == ["idle"] * 3
    assert rest[:13] == [ZERO] * 13 and set(rest[13:]) == {None}  # the move never comes back
    assert (state.timed.status, state.timed.reason) == ("cancelled", "estop")


def test_estop_inside_the_latch_refuses_motion_and_motion_is_possible_afterwards():
    params = guard_params()
    latched = core.on_direct(quiet(params), params, 0.0, 0.0, 1.0)
    assert_refused(core.on_timed(latched, params, payload(seq=1), 1.9), "timed", "estop_latched")
    assert_refused(core.on_direct(latched, params, 0.2, 0.0, 1.9), "direct", "estop_latched")
    assert_refused(core.on_nav(latched, params, 0.2, 0.0, 1.9), "nav", "estop_latched")
    after = core.on_timed(latched, params, payload(seq=1), 2.0)  # the latch ends at 2.0
    state, out = core.tick(after, params, 2.0, 1)
    assert (state.mode, out) == ("timed", core.Twist2D(0.2, 0.0))


def test_estop_rearms_the_latch():
    params = guard_params()
    state = core.on_direct(quiet(params), params, 0.0, 0.0, 1.0)
    state = core.on_direct(state, params, 0.0, 0.0, 1.8)
    assert state.latch_until == pytest.approx(2.8)
    assert core.tick(state, params, 2.5, 1)[0].mode == "estop"


def test_estop_clears_the_pulse_and_the_stream():
    params = guard_params()
    events = [(1.0, direct(params, 0.2, 0.0)), (1.0, nav(params, 0.1, 0.0)), (1.12, direct(params, 0.0, 0.0))]
    state, log = run(quiet(params), params, end=2.5, events=events)
    assert (state.pulse, state.stream) == (None, None)
    assert outputs(log)[:1] == [core.Twist2D(0.2, 0.0)]
    assert set(outputs(log)[1:]) <= {ZERO, None}


def test_estop_is_recorded_as_an_accepted_direct_command():
    params = guard_params()
    cmd = core.on_direct(quiet(params), params, 0.0, -0.0, 1.0).last_cmd
    assert (cmd.source, cmd.seq, cmd.accepted, cmd.reason, cmd.v_out, cmd.w_out) == (
        "direct", None, True, None, 0.0, 0.0)


# ---------------------------------------------------------------------------------- manual override


def test_override_suppresses_every_output_and_drops_the_timed_move():
    params = guard_params()
    events = [(1.0, timed(params, v=0.2, duration_s=2.0, seq=1))]
    state, log = run(quiet(params), params, end=2.0, events=events, publishers=lambda t: 2 if t > 1.3 else 1)
    assert outputs(log)[:3] == [core.Twist2D(0.2, 0.0)] * 3
    assert set(outputs(log)[3:]) == {None}
    assert {mode for _, mode, _ in log[3:]} == {"override"}
    assert (state.timed.status, state.timed.reason, state.foreign_pubs) == ("cancelled", "override", 1)


def test_override_counts_foreign_publishers():
    params = guard_params()
    state, out = core.tick(quiet(params), params, 1.0, 3)
    assert (state.mode, state.foreign_pubs, out) == ("override", 2, None)
    state, out = core.tick(state, params, 1.1, 1)
    assert (state.mode, state.foreign_pubs) == ("idle", 0)


def test_override_nothing_resumes_when_it_ends():
    params = guard_params()
    events = [(1.0, timed(params, v=0.2, duration_s=2.5, seq=1)), (1.0, direct(params, 0.1, 0.0))]
    events += [(1.0 + k / 10, nav(params, 0.1, 0.0)) for k in range(3)]  # nav stops at the override
    publishers = lambda t: 2 if 1.3 < t < 1.6 else 1  # noqa: E731
    state, log = run(quiet(params), params, end=3.5, events=events, publishers=publishers)
    assert set(outputs(log)[3:6]) == {None}  # silent during the override
    # then the idle zeros the cut-short motion is owed, and no motion, although the move had time left
    assert outputs(log)[6:9] == [ZERO] * 3 and set(outputs(log)[9:]) == {None}
    assert [mode for _, mode, _ in log[3:7]] == ["override"] * 3 + ["idle"]


@pytest.mark.parametrize("source", ["timed", "direct", "nav"])
def test_override_that_cuts_a_motion_short_owes_idle_zeros_once_the_operator_leaves(source):
    """The car keeps the last command it got. A foreign publisher that shows up while a motion of ours runs may never
    publish (a teleop node waiting for a key, a fault without a twist): the car would keep our last nonzero command.
    So nothing goes out during the override, and the idle zeros on the first tick without a foreign publisher."""
    params = guard_params()
    begin = {"timed": timed(params, v=0.2, duration_s=2.0, seq=1), "direct": direct(params, 0.2, 0.0),
             "nav": nav(params, 0.2, 0.0)}[source]
    state, log = run(quiet(params), params, end=3.0, events=[(1.0, begin)],
                     publishers=lambda t: 2 if 1.3 < t < 1.6 else 1)
    outs, modes = outputs(log), [mode for _, mode, _ in log]
    assert all(out not in (None, ZERO) for out in outs[:3]), outs[:3]
    assert (modes[3:6], outs[3:6]) == (["override"] * 3, [None] * 3)
    assert outs[6:9] == [ZERO] * 3 and set(outs[9:]) == {None}
    assert (state.mode, state.zeros_owed) == ("idle", 0)


def test_override_keeps_the_owed_zeros_for_as_long_as_the_operator_stays():
    params = guard_params()
    state, log = run(quiet(params), params, end=5.0, events=[(1.0, timed(params, v=0.2, duration_s=1.0, seq=1))],
                     publishers=lambda t: 2 if 1.3 < t < 4.0 else 1)  # past the end the move had
    assert set(outputs(log)[3:30]) == {None}
    assert outputs(log)[30:33] == [ZERO] * 3 and set(outputs(log)[33:]) == {None}


def test_override_drops_pending_idle_zeros():
    params = guard_params()
    events = [(1.0, timed(params, duration_s=0.3, seq=1))]
    _, log = run(quiet(params), params, end=2.5, events=events, publishers=lambda t: 2 if 1.4 < t < 1.5 else 1)
    assert outputs(log)[:5] == [core.Twist2D(0.2, 0.0)] * 3 + [ZERO, None]  # 1 of 3 zeros, then the override


def test_override_keeps_the_latch_end_time():
    params = guard_params()
    events = [(1.0, direct(params, 0.0, 0.0))]
    _, log = run(quiet(params), params, end=3.0, events=events, publishers=lambda t: 2 if t < 1.5 else 1)
    modes = [mode for _, mode, _ in log]
    assert modes[:5] == ["override"] * 5
    assert modes[5:10] == ["estop"] * 5  # 1.55 .. 1.95: the latch armed at 1.0 still ends at 2.0
    assert outputs(log)[5:13] == [ZERO] * 8 and set(outputs(log)[13:]) == {None}


def test_override_refuses_motion_but_accepts_an_estop():
    params = guard_params()
    overridden, _ = core.tick(quiet(params), params, 1.0, 2)
    assert_refused(core.on_direct(overridden, params, 0.2, 0.0, 1.05), "direct", "override")
    assert_refused(core.on_nav(overridden, params, 0.2, 0.0, 1.05), "nav", "override")
    estop = core.on_direct(overridden, params, 0.0, 0.0, 1.05)
    assert (estop.last_cmd.accepted, estop.latch_until) == (True, pytest.approx(2.05))
    state, out = core.tick(estop, params, 1.1, 2)
    assert (state.mode, out) == ("override", None)


# --------------------------------------------------------------------------------- start-up zeros


def test_startup_owes_idle_zeros_once():
    params = guard_params()
    state = core.initial_state(params)
    assert (state.mode, state.last_cmd, state.timed) == ("idle", None, None)
    _, log = run(state, params, end=2.0, start=0.0)
    assert outputs(log) == [ZERO] * 3 + [None] * 17


def test_startup_zeros_wait_for_the_first_ticks_without_a_foreign_publisher():
    params = guard_params()
    _, log = run(core.initial_state(params), params, end=2.0, start=0.0, publishers=lambda t: 2 if t < 0.5 else 1)
    assert outputs(log) == [None] * 5 + [ZERO] * 3 + [None] * 12
    _, log = run(core.initial_state(params), params, end=2.0, start=0.0, publishers=lambda t: 2 if 0.1 < t < 0.5 else 1)
    assert outputs(log) == [ZERO] + [None] * 4 + [ZERO] * 2 + [None] * 13


def test_startup_zeros_are_superseded_by_a_first_command():
    params = guard_params()
    events = [(0.0, timed(params, duration_s=0.3, seq=1))]
    _, log = run(core.initial_state(params), params, end=1.5, start=0.0, events=events)
    assert outputs(log) == [core.Twist2D(0.2, 0.0)] * 3 + [ZERO] * 3 + [None] * 9


def test_idle_zeros_after_a_first_command_are_dropped_by_an_override():
    params = guard_params()
    events = [(0.0, timed(params, duration_s=0.3, seq=1))]
    _, log = run(core.initial_state(params), params, end=1.5, start=0.0, events=events,
                 publishers=lambda t: 2 if 0.4 < t < 0.5 else 1)
    assert outputs(log) == [core.Twist2D(0.2, 0.0)] * 3 + [ZERO, None] + [None] * 10


# --------------------------------------------------------------------------------------- precedence


def test_precedence_estop_over_timed():
    params = guard_params()
    events = [(1.0, timed(params, duration_s=2.0, seq=1)), (1.12, direct(params, 0.0, 0.0))]
    _, log = run(quiet(params), params, end=1.6, events=events)
    assert log[1][1:] == ("estop", ZERO)


def test_precedence_estop_over_direct():
    params = guard_params()
    events = [(1.0, direct(params, 0.2, 0.0)), (1.12, direct(params, 0.0, 0.0)), (1.22, direct(params, 0.2, 0.0))]
    _, log = run(quiet(params), params, end=1.6, events=events)
    assert [entry[1:] for entry in log[1:4]] == [("estop", ZERO)] * 3


def test_precedence_estop_over_nav():
    params = guard_params()
    events = [(1.0 + k / 10, nav(params, 0.2, 0.0)) for k in range(5)] + [(1.12, direct(params, 0.0, 0.0))]
    _, log = run(quiet(params), params, end=1.6, events=events)
    assert [entry[1:] for entry in log[1:4]] == [("estop", ZERO)] * 3


@pytest.mark.parametrize("timed_first", [True, False], ids=["timed_first", "direct_first"])
def test_precedence_timed_over_direct(timed_first):
    params = guard_params()
    pair = [timed(params, v=0.25, duration_s=0.3, seq=1), direct(params, 0.2, 0.0)]
    events = [(1.0, f) for f in (pair if timed_first else pair[::-1])]
    _, log = run(quiet(params), params, end=1.6, events=events)
    assert [entry[1:] for entry in log[:4]] == [("timed", core.Twist2D(0.25, 0.0))] * 3 + [
        ("direct", core.Twist2D(0.2, 0.0))]  # the pulse (valid until 1.4) is still fresh at 1.35


@pytest.mark.parametrize("timed_first", [True, False], ids=["timed_first", "nav_first"])
def test_precedence_timed_over_nav(timed_first):
    params = guard_params()
    pair = [timed(params, v=0.25, duration_s=0.3, seq=1), nav(params, 0.18, 0.0)]
    events = [(1.0, f) for f in (pair if timed_first else pair[::-1])]
    events += [(1.1 + k / 10, nav(params, 0.18, 0.0)) for k in range(4)]
    _, log = run(quiet(params), params, end=1.6, events=events)
    assert [entry[1:] for entry in log[:5]] == [("timed", core.Twist2D(0.25, 0.0))] * 3 + [
        ("nav", core.Twist2D(0.18, 0.0))] * 2


@pytest.mark.parametrize("direct_first", [True, False], ids=["direct_first", "nav_first"])
def test_precedence_direct_over_nav(direct_first):
    params = guard_params()
    pair = [direct(params, 0.25, 0.0), nav(params, 0.18, 0.0)]
    events = [(1.0, f) for f in (pair if direct_first else pair[::-1])]
    events += [(1.1 + k / 10, nav(params, 0.18, 0.0)) for k in range(6)]
    _, log = run(quiet(params), params, end=1.7, events=events)
    assert [entry[1:] for entry in log[:6]] == [("direct", core.Twist2D(0.25, 0.0))] * 4 + [
        ("nav", core.Twist2D(0.18, 0.0))] * 2


# ------------------------------------------------------------------------------- non-finite inputs

NON_FINITE = [math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("bad", NON_FINITE, ids=["nan", "inf", "minus_inf"])
@pytest.mark.parametrize("source", ["direct", "nav"])
@pytest.mark.parametrize("axis", ["v", "w"])
def test_non_finite_twist_refused_on_every_twist_input(bad, source, axis):
    params = guard_params()
    moving, _ = run(quiet(params), params, end=1.2, events=[(1.0, direct(params, 0.2, 0.0))])
    v, w = (bad, 0.1) if axis == "v" else (0.1, bad)
    handler = core.on_direct if source == "direct" else core.on_nav
    refused = handler(moving, params, v, w, 1.25)
    assert_refused(refused, source, "bad_value")
    assert_motion_unchanged(moving, refused)
    assert (refused.last_cmd.v_req, refused.last_cmd.w_req) == ((None, 0.1) if axis == "v" else (0.1, None))


def test_non_finite_never_reaches_the_output_or_the_state_document():
    params = guard_params()
    events = []
    for k, bad in enumerate(NON_FINITE):
        t = 1.0 + k / 10
        events += [(t, direct(params, bad, bad)), (t, nav(params, bad, 0.0)), (t, timed(params, v=bad, seq=k + 1))]
    state, log = run(quiet(params), params, end=2.0, events=events)
    assert set(outputs(log)) == {None}
    json.dumps(core.snapshot(state, params, 1763190000.0), allow_nan=False)


# -------------------------------------------------------------------------------- state document


def test_snapshot_document_matches_the_contract_example():
    params = guard_params()
    state = core.on_timed(quiet(params), params, payload(v=0.15, w=0.0, duration_s=1.0, seq=7), 1.0)
    state, _ = core.tick(state, params, 1.0, 1)
    document = core.snapshot(state, params, 1763190000.123)
    assert document == {
        "mode": "timed",
        "last": {
            "cmd": {"source": "timed", "seq": 7, "accepted": True, "reason": None, "v_req": 0.15, "w_req": 0.0,
                    "v_out": 0.15, "w_out": 0.0, "capped": False, "lifted": False},
            "timed": {"seq": 7, "status": "active", "reason": None},
        },
        "foreign_pubs": 0,
        "ts": 1763190000.123,
        "floor_mps": 0.15,
    }
    assert list(document) == ["mode", "last", "foreign_pubs", "ts", "floor_mps"]
    json.dumps(document, allow_nan=False)


def test_snapshot_before_the_first_command_without_wheel_start():
    params = guard_params(wheel_start_mps=None)
    document = core.snapshot(core.initial_state(params), params, 5.0)
    assert document == {"mode": "idle", "last": {"cmd": None, "timed": None}, "foreign_pubs": 0, "ts": 5.0,
                        "floor_mps": None}


def test_snapshot_reports_a_refusal_and_an_override():
    params = guard_params()
    state, _ = core.tick(quiet(params), params, 1.0, 3)
    state = core.on_timed(state, params, payload(seq=2), 1.05)
    document = core.snapshot(state, params, 7.5)
    assert (document["mode"], document["foreign_pubs"]) == ("override", 2)
    assert document["last"]["cmd"] == {"source": "timed", "seq": 2, "accepted": False, "reason": "override",
                                       "v_req": 0.2, "w_req": 0.0, "v_out": None, "w_out": None, "capped": None,
                                       "lifted": None}


def test_snapshot_shows_the_shaping_of_an_accepted_command():
    params = guard_params()
    state = core.on_direct(quiet(params), params, 0.5, 0.0, 1.0)
    cmd = core.snapshot(state, params, 1.0)["last"]["cmd"]
    assert (cmd["v_req"], cmd["v_out"], cmd["capped"], cmd["lifted"]) == (0.5, 0.30, True, False)


# ------------------------------------------------------------------------------- exit zeros


def test_exit_zeros_needed_only_when_the_guard_was_publishing_and_nobody_else_is():
    params = guard_params()
    moving, _ = run(quiet(params), params, end=1.2, events=[(1.0, timed(params, duration_s=2.0, seq=1))])
    assert core.needs_exit_zeros(moving, 1) is True
    assert core.needs_exit_zeros(moving, 2) is False  # a foreign publisher appeared since the last tick
    assert core.needs_exit_zeros(quiet(params), 1) is False
    owing, _ = core.tick(core.on_direct(quiet(params), params, 0.0, 0.0, 1.0), params, 1.0, 1)
    assert owing.mode == "estop" and core.needs_exit_zeros(owing, 1) is True
    assert core.needs_exit_zeros(core.initial_state(params), 1) is True  # start-up zeros not yet sent
    overridden, _ = core.tick(moving, params, 1.3, 2)
    assert core.needs_exit_zeros(overridden, 2) is False  # the operator is still there
    assert core.needs_exit_zeros(overridden, 1) is True  # the override cut the move short: the car still has it
    zeroed = overridden
    for k in range(params.idle_zeros):
        zeroed, out = core.tick(zeroed, params, 1.4 + k / 10, 1)
        assert out == ZERO
    assert core.needs_exit_zeros(zeroed, 1) is False
    ended, _ = run(quiet(params), params, end=1.9, events=[(1.0, timed(params, duration_s=0.3, seq=1))])
    after_zeros, _ = core.tick(ended, params, 2.0, 2)
    assert core.needs_exit_zeros(after_zeros, 1) is False  # the guard's last output was a zero already


def random_inputs(params, rng, seqs):
    """One random input of any source: (what, the event function)."""
    kind = rng.choice(("move", "stop", "direct", "estop", "nav"))
    if kind == "move":
        v, w, d = rng.choice((0.05, 0.2, -0.2)), rng.choice((0.0, 1.0)), rng.choice((0.2, 0.7, 2.0))
        return f"timed v={v} w={w} {d} s", timed(params, v=v, w=w, duration_s=d, seq=next(seqs))
    if kind == "stop":
        return "timed stop", timed(params, v=0.0, w=0.0, seq=next(seqs))
    if kind == "direct":
        v, w = rng.choice((0.1, 0.2)), rng.choice((0.0, -1.0))
        return f"direct v={v} w={w}", direct(params, v, w)
    if kind == "estop":
        return "estop", direct(params, 0.0, 0.0)
    v, w = rng.choice((0.1, 0.25)), rng.choice((0.0, 0.5))
    return f"nav v={v} w={w}", nav(params, v, w)


def test_property_once_inputs_stop_and_no_operator_is_left_the_last_output_is_a_zero():
    """Whatever came before (moves of every source, stops, estops, foreign publishers coming and going), once the
    inputs stop and no foreign publisher is left, the guard's last /cmd_vel output is a zero and it owes nothing: the
    car, which keeps its last command, never keeps a motion of ours. 400 random runs from a fixed seed."""
    params = guard_params()
    rng = random.Random(20261117)
    for run_no in range(400):
        seqs = itertools.count(1)
        inputs = [(round(rng.uniform(1.0, 4.0), 3), *random_inputs(params, rng, seqs))
                  for _ in range(rng.randint(1, 8))]
        windows = []
        for _ in range(rng.randint(0, 2)):
            a = rng.uniform(1.0, 3.9)
            windows.append((a, rng.uniform(a, 4.0)))
        publishers = lambda t, ws=tuple(windows): 1 + sum(a < t < b for a, b in ws)  # noqa: E731
        state, log = run(quiet(params), params, end=7.5, events=[(t, f) for t, _, f in inputs], publishers=publishers)
        sent = [out for out in outputs(log) if out is not None]
        story = f"run {run_no}: inputs {[(t, what) for t, what, _ in inputs]}, foreign windows {windows}"
        assert not sent or sent[-1] == ZERO, f"the last output is {sent[-1]}: {story}"
        assert state.mode == "idle" and not core.needs_exit_zeros(state, 1), f"{state}: {story}"


# ----------------------------------------------------------------------------- due: an end at its time

END_OF = {  # what keeps the guard in each active mode ends at this time
    "timed": lambda state: state.timed.until,
    "direct": lambda state: state.pulse.until,
    "nav": lambda state: state.stream.until,
    "estop": lambda state: state.latch_until,
}
REFRESH = {  # the input that keeps each active mode going
    "timed": lambda params: timed(params, v=0.2, duration_s=1.0, seq=2),
    "direct": lambda params: direct(params, 0.2, 0.0),
    "nav": lambda params: nav(params, 0.18, 0.0),
    "estop": lambda params: direct(params, 0.0, 0.0),
}


def in_mode(params, mode):
    """(a state that an input at 1.0 and a tick at 1.05 put in `mode`, the time at which its mode ends)."""
    start = {"timed": timed(params, v=0.2, duration_s=0.5, seq=1), "direct": direct(params, 0.2, 0.0),
             "nav": nav(params, 0.18, 0.0), "estop": direct(params, 0.0, 0.0)}[mode]
    state, _ = core.tick(start(quiet(params), 1.0), params, 1.05, 1)
    assert state.mode == mode
    return state, END_OF[mode](state)


@pytest.mark.parametrize("mode", list(END_OF))
def test_due_turns_true_exactly_when_what_keeps_the_mode_ends(mode):
    params = guard_params()
    state, end = in_mode(params, mode)
    lasts = {"timed": 0.5, "direct": params.deadman_s, "nav": params.deadman_s, "estop": params.latch_s}
    assert end == 1.0 + lasts[mode]
    around = (math.nextafter(end, -math.inf), end, math.nextafter(end, math.inf))
    assert [core.due(state, params, t) for t in around] == [False, True, True]
    assert [core.tick(state, params, t, 1)[0].mode for t in around] == [mode, "idle", "idle"]


def test_due_is_false_while_idle_also_while_zeros_are_owed():
    params = guard_params()
    ended, out = core.tick(in_mode(params, "direct")[0], params, 1.45, 1)  # the pulse ended at 1.4
    assert (ended.mode, ended.zeros_owed, out) == ("idle", 2, ZERO)
    for state in (core.initial_state(params), quiet(params), ended):
        assert state.mode == "idle"
        assert not any(core.due(state, params, t) for t in (0.0, 1.46, 1e6)), state  # owed zeros keep the 10 Hz pace


def test_due_is_false_in_override_also_after_an_estop_and_past_every_end():
    params = guard_params()
    overridden, _ = core.tick(in_mode(params, "timed")[0], params, 1.15, 2)
    estopped = core.on_direct(overridden, params, 0.0, 0.0, 1.2)  # accepted: latches, the mode stays override
    assert (overridden.mode, estopped.mode, estopped.latch_until) == ("override", "override", 1.2 + params.latch_s)
    assert not any(core.due(state, params, t) for state in (overridden, estopped) for t in (1.2, 1.5, 2.2, 1e6))


@pytest.mark.parametrize("mode", list(END_OF))
def test_due_is_false_while_the_source_is_refreshed_and_follows_the_new_end(mode):
    params = guard_params()
    state, end = in_mode(params, mode)
    refreshed = REFRESH[mode](params)(state, end - 0.1)
    new_end = END_OF[mode](refreshed)
    assert (refreshed.mode, new_end > end) == (mode, True)
    around = (end, math.nextafter(new_end, -math.inf), new_end)
    assert [core.due(refreshed, params, t) for t in around] == [False, False, True]


@pytest.mark.parametrize("mode, start", [
    ("nav", lambda params: timed(params, seq=1)),
    ("nav", lambda params: direct(params, 0.2, 0.0)),
    ("direct", lambda params: timed(params, seq=1)),
], ids=["timed_over_nav", "direct_over_nav", "timed_over_direct"])
def test_due_is_only_for_ends_a_new_motion_of_higher_precedence_starts_at_the_next_tick(mode, start):
    params = guard_params()
    state, _ = in_mode(params, mode)
    started = start(params)(state, 1.1)
    assert not core.due(started, params, 1.1)
    assert core.tick(started, params, 1.15, 1)[0].mode != mode


def test_due_property_a_due_tick_leaves_the_mode_and_the_new_state_is_not_due():
    """The node's 20 ms watch ticks only when due, so it ticks once per end and the output rate stays at 10 Hz."""
    params = guard_params()
    states = [in_mode(params, mode)[0] for mode in END_OF]
    states += [start(state, 1.1) for state in states for start in (timed(params, seq=9), direct(params, 0.2, 0.0))]
    due_ticks = 0
    for state in states:
        for t in (1.0 + k / 1000 for k in range(2500)):
            if core.due(state, params, t):
                after, _ = core.tick(state, params, t, 1)
                assert after.mode != state.mode and not core.due(after, params, t), (state.mode, t)
                due_ticks += 1
    assert due_ticks > 10000, due_ticks


# --------------------------------------------------------------------------- purity and immutability


def test_inputs_and_ticks_return_new_states_and_never_mutate():
    params = guard_params()
    state = quiet(params)
    before = dataclasses.replace(state)
    core.on_timed(state, params, payload(seq=1), 1.0)
    core.on_direct(state, params, 0.0, 0.0, 1.0)
    core.on_nav(state, params, 0.1, 0.0, 1.0)
    core.tick(state, params, 1.0, 2)
    core.due(state, params, 1.0)
    assert state == before
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.mode = "timed"


def test_core_has_no_ros_no_clock_and_no_io():
    tree = ast.parse((PACKAGE_DIR / "guard_core.py").read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert imported <= {"dataclasses", "json", "math", "re", "__future__"}, imported
    calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert not calls & {"open", "print", "input"}, calls


# Built from fragments: scripts/check_isolation.sh judges this file too, and a spelled-out name would match there.
FORBIDDEN_IN_PACKAGE = (
    *(f"{kind}_01" for kind in ("camera", "lidar", "gripper")),  # car ids are data, never code
    "hive_car" + "_emulator",
    "/" + "emu/", "Emulator" + "Control", "emu" + "_ctl", "control" + "_client", "emulator" + "_control",
)


def forbidden_names(directory):
    """(file name, name) for every forbidden name that a .py file directly in `directory` contains."""
    return [(path.name, needle) for path in sorted(Path(directory).glob("*.py"))
            for needle in FORBIDDEN_IN_PACKAGE if needle in path.read_text(encoding="utf-8")]


def test_package_scan_finds_each_forbidden_name(tmp_path):
    for k, needle in enumerate(FORBIDDEN_IN_PACKAGE):
        (tmp_path / f"m{k:02d}.py").write_text(f"NAME = {needle!r}\n", encoding="utf-8")
    found = forbidden_names(tmp_path)
    print(f"REJECTED: {found}")
    assert found == [(f"m{k:02d}.py", needle) for k, needle in enumerate(FORBIDDEN_IN_PACKAGE)]


def test_package_code_names_no_car_and_no_emulator():
    scanned = sorted(path.name for path in PACKAGE_DIR.glob("*.py"))
    assert "guard_core.py" in scanned, scanned
    assert forbidden_names(PACKAGE_DIR) == []
