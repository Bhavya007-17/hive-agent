"""scripts/a10_probe.py (Phase A10): the pure parts of the probe (no ROS), judged on bad cases first."""
import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import a10_probe  # noqa: E402
from hive_agent.act.agenticros import SeqSource  # noqa: E402
from hive_car_stack import guard_core  # noqa: E402

GUARD = guard_core.params_from_dict({"schema": "hive.guard-params.v1", "robot_id": "robot_a", "cmd_vel_topic": "/cmd_vel",
                                     "v_max_mps": 0.30, "w_max_radps": 2.0, "wheel_base_m": 0.2032,
                                     "wheel_start_mps": 0.15})


def _idle_guard():
    state = guard_core.initial_state(GUARD)
    for k in range(GUARD.idle_zeros):
        state, _ = guard_core.tick(state, GUARD, k / 10, 1)
    state, _ = guard_core.tick(state, GUARD, 0.5, 1)
    assert state.mode == "idle"
    return state


def _timed(state, seq, now):
    return guard_core.on_timed(state, GUARD, json.dumps({"v": 0.25, "w": 0.0, "duration_s": 0.3, "seq": seq}), now)


def _after_an_instance_move():
    """the guard after the instance's last timed_move (its safety-stop zero after a failed or canceled goal)"""
    state = _timed(_idle_guard(), SeqSource().next(), 1.0)
    return _timed(state, SeqSource().next(), 1.05)


def test_old_leg_seq_base_refused_after_an_instance_move():
    """the bad case pilot s112 hit: the old base (wall ms mod 1e9) lies below the instance's wall-ms seq"""
    old = int(time.time() * 1000) % 1_000_000_000 + 1
    cmd = _timed(_after_an_instance_move(), old, 1.2).last_cmd
    assert (cmd.accepted, cmd.reason) == (False, "stale_seq")


def test_leg_seq_accepted_after_an_instance_move():
    seqs = a10_probe.leg_seqs()
    state = _timed(_after_an_instance_move(), seqs.next(), 1.2)
    assert (state.last_cmd.accepted, state.timed is not None) == (True, True)
    second = _timed(state, seqs.next(), 1.4)
    assert second.last_cmd.accepted and second.last_seq > state.last_seq


@pytest.mark.parametrize("text", ["0.2,0", "0.2,0,1,4", "a,0,1", "0.2,0,0", "0.2,0,-1", "nan,0,1", "0.2,inf,1"])
def test_bad_leg_refused(text):
    with pytest.raises(ValueError):
        a10_probe.parse_legs([text])


def test_legs_parse_in_order():
    assert a10_probe.parse_legs(["0.2,0,5", "0.15,0.6,2.6"]) == [(0.2, 0.0, 5.0), (0.15, 0.6, 2.6)]
    assert a10_probe.parse_legs(None) == []


@pytest.mark.parametrize("text", ["car_a,1,2,3", ",1,2,3@1", "car_a,1,2@1", "car_a,1,2,3@-1", "car_a,1,2,x@1",
                                  "car_a,1,nan,0@1"])
def test_bad_set_pose_refused(text):
    with pytest.raises(ValueError):
        a10_probe.parse_set_pose([text])


def test_set_poses_sorted_by_time():
    assert a10_probe.parse_set_pose(["car_b,1,2,0@5", "car_a,0.6,1.25,3.14@2.5"]) == [
        (2.5, "car_a", 0.6, 1.25, 3.14), (5.0, "car_b", 1.0, 2.0, 0.0)]


def test_bad_set_pose_never_holds_the_watch_loop():
    """pilot 12: set-pose run in the spin loop held the ROS callbacks ~0.6 s, so their receive times came late"""
    got, release = [], threading.Event()

    def slow(cmd, **kw):
        release.wait(5)
        return subprocess.CompletedProcess(cmd, 0, stdout="set car_a\n", stderr="")

    thread = a10_probe.start_set_pose(("car_a", 1.0, 2.0, 0.5), got.append, runner=slow)
    assert got == [] and thread.is_alive()  # the caller is back while set-pose runs: the watch keeps spinning
    release.set()
    thread.join(5)
    (event,) = got
    assert {k: event[k] for k in ("src", "car", "x", "y", "yaw", "rc", "out")} == {
        "src": "set_pose", "car": "car_a", "x": 1.0, "y": 2.0, "yaw": 0.5, "rc": 0, "out": "set car_a"}
    assert event["sent_ts"] <= event["ts"]


TRUTH_LINE = "emulated truth t=1.00 | car_a x=1.0000 y=2.0000 yaw=+0.0000 vl=+0.000 vr=+0.000 pwm=0/0 blocked=0\n"


def _truth_popen(lines, release):
    """a fake `emu_ctl.py watch` process: its stdout gives `lines` once `release` is set"""
    class Proc:
        def __init__(self, cmd, **kw):
            self.cmd, self.stdout = cmd, self._lines()

        @staticmethod
        def _lines():
            release.wait(5)
            yield from lines

    return Proc


def test_bad_a_watch_starts_only_once_its_truth_flows():
    """gated run 1, b_uturn: the pose subscription came up before the truth stream's first line, so the watch's first
    pose had no truth before it. start_truth returns only after a truth sample of a watched car is recorded."""
    got, release = [], threading.Event()
    threading.Timer(0.3, release.set).start()
    t0 = time.monotonic()
    proc, ok = a10_probe.start_truth(["emu"], ("car_a",), got.append, 5.0, popen=_truth_popen([TRUTH_LINE], release))
    assert ok and time.monotonic() - t0 >= 0.3 and proc.cmd == ["emu"]
    assert [(e["src"], e["car"], e["x"]) for e in got] == [("truth", "car_a", 1.0)]


def test_bad_a_truth_stream_that_never_starts_fails_in_time():
    release = threading.Event()
    t0 = time.monotonic()
    _, ok = a10_probe.start_truth(["emu"], ("car_a",), [].append, 0.3, popen=_truth_popen([TRUTH_LINE], release))
    release.set()
    assert not ok and time.monotonic() - t0 < 2


def test_bad_truth_of_other_cars_does_not_start_the_watch():
    release = threading.Event()
    release.set()
    got = []
    _, ok = a10_probe.start_truth(["emu"], ("car_b",), got.append, 0.5, popen=_truth_popen([TRUTH_LINE], release))
    assert not ok and got == []


def test_bad_set_pose_timeout_is_recorded_not_raised():
    def hangs(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    got = []
    a10_probe.start_set_pose(("car_a", 1.0, 2.0, 0.0), got.append, runner=hangs).join(5)
    assert got[0]["rc"] is None and "timeout" in got[0]["out"]


def test_chunks_cut_long_legs_back_to_back():
    got = a10_probe.chunks([(0.2, 0.0, 5.0), (0.15, 0.6, 2.6)], chunk_s=2.5)
    assert [(s, v, w) for s, v, w, _ in got] == [(0.0, 0.2, 0.0), (2.5, 0.2, 0.0), (5.0, 0.15, 0.6), (7.5, 0.15, 0.6)]
    assert [d for *_, d in got] == pytest.approx([2.5, 2.5, 2.5, 0.1])
    assert sum(d for *_, d in got) == pytest.approx(7.6)
    assert a10_probe.chunks([]) == []


def test_route_window_refuses_nothing_and_a_full_circle():
    with pytest.raises(ValueError):
        a10_probe.route_window([], (0.0, 0.0, 0.0))
    ring = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in range(0, 360, 10)]
    with pytest.raises(ValueError, match="no window"):
        a10_probe.route_window(ring, (0.0, 0.0, 0.0))


def test_route_window_is_in_the_laser_frame_not_the_map():
    # a point due east of a laser that faces north is at -90 deg in the scan, not at 0
    b0, b1, _, _ = a10_probe.route_window([(1.0, 0.0)], (0.0, 0.0, math.pi / 2), margin_deg=5.0)
    assert (b0, b1) == (-95.0, -85.0)


def test_route_window_holds_every_point_with_margins():
    got = a10_probe.route_window([(1.0, 0.0), (1.0, 1.0)], (0.0, 0.0, 0.0), margin_deg=10.0, range_margin=0.3)
    assert got == (-10.0, 55.0, 0.7, round(math.sqrt(2) + 0.3, 2))


def test_route_window_wraps_through_180_as_teach_reads_it():
    # bearings 174.3 and -174.3: the short arc crosses 180, so FROM > TO (teach route wraps the window)
    b0, b1, _, _ = a10_probe.route_window([(-1.0, 0.1), (-1.0, -0.1)], (0.0, 0.0, 0.0), margin_deg=10.0)
    assert (b0, b1) == (164.3, -164.3)
    assert b0 > b1


def test_between_zones_drops_a_point_inside_a_zone_or_its_buffer():
    # bad cases first: the carrier's spot inside the from zone, and one 0.2 m past its edge, are not the corridor
    from_zone, to_zone = (0.0, 0.0, 1.0, 1.0), (3.0, 3.0, 4.0, 4.0)
    got = a10_probe.between_zones([(0.5, 0.5), (1.2, 0.5), (2.0, 0.5), (2.5, 0.5), (3.5, 3.5)],
                                  [from_zone, to_zone], 0.3)
    assert (0.5, 0.5) not in got and (1.2, 0.5) not in got and (3.5, 3.5) not in got


def test_between_zones_keeps_the_corridor_between_the_buffers_in_order():
    pts = [(0.5, 0.5), (1.31, 0.5), (2.0, 0.5), (2.69, 0.5), (3.5, 0.5)]
    got = a10_probe.between_zones(pts, [(0.0, 0.0, 1.0, 1.0), (3.0, 0.0, 4.0, 1.0)], 0.3)
    assert got == [(1.31, 0.5), (2.0, 0.5), (2.69, 0.5)]
    assert pts[0] == (0.5, 0.5) and len(pts) == 5  # the input is not changed


def test_between_zones_refuses_a_route_with_no_corridor_left():
    with pytest.raises(ValueError, match="between"):
        a10_probe.between_zones([(0.5, 0.5), (1.1, 0.5)], [(0.0, 0.0, 1.0, 1.0)], 0.3)


def test_between_zones_refuses_a_negative_buffer():
    with pytest.raises(ValueError, match="buffer"):
        a10_probe.between_zones([(2.0, 0.5), (2.5, 0.5)], [(0.0, 0.0, 1.0, 1.0)], -0.1)


def test_route_window_never_starts_inside_the_observer():
    _, _, d0, _ = a10_probe.route_window([(0.2, 0.0), (1.0, 0.0)], (0.0, 0.0, 0.0), range_margin=0.3)
    assert d0 == a10_probe.MIN_RANGE_M


class _Msg:
    def __init__(self, data):
        self.data = data


@pytest.mark.parametrize("data,want", [("not json", {"raw": "not json"}), ("[1, 2]", {"raw": [1, 2]}),
                                       ('{"ok": true, "epoch": 3}', {"ok": True, "epoch": 3})])
def test_string_json_never_raises(data, want):
    assert a10_probe._string_json(_Msg(data)) == want


def test_bad_a_watch_without_its_until_file_runs_its_seconds(tmp_path):
    flag = tmp_path / "stop"
    assert not a10_probe.watch_done(1.0, 5.0, str(flag))
    assert not a10_probe.watch_done(1.0, 5.0, None)
    assert a10_probe.watch_done(5.0, 5.0, str(flag))  # --seconds still bounds it


def test_an_until_file_ends_the_watch_early(tmp_path):
    flag = tmp_path / "stop"
    flag.touch()
    assert a10_probe.watch_done(1.0, 5.0, str(flag))
