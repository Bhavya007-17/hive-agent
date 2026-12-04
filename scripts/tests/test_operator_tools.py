"""scripts/operator_tools.py (Phase A12): the truth-free operator commands. Bad cases first: a wrong domain, a
placeholder car, no "go" on the desktop, a confirm move above the cap; then what is sent when it is allowed. The
ROS side (send_goto / send_confirm) is replaced here; the emulated fleet runs it in the a10/a11 harnesses."""
import io
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import operator_tools  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
TOOL = REPO / "scripts" / "operator_tools.py"
IPS = {"camera_01": "192.168.50.11", "lidar_01": "192.168.50.12", "gripper_01": "192.168.50.13"}


def scratch_root(tmp_path):
    """A fleet root whose desktop profile has its three cars filled (scratch IPs, never dialled here)."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "fleet.laptop.yaml").write_text((REPO / "fleet.laptop.yaml").read_text())
    doc = yaml.safe_load((REPO / "fleet.desktop.yaml").read_text())
    doc["car_rmw"] = "rmw_cyclonedds_cpp"
    for robot in doc["robots"]:
        if robot["id"] in IPS:
            robot.update(ip=IPS[robot["id"]], placeholder=False)
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    for name in ("robots", "arena", "knowledge"):
        if (REPO / name).exists():
            os.symlink(REPO / name, root / name)
    return root


class Sends:
    """Stands in for the ROS side: records every call, never touches a graph."""

    def __init__(self, goto_status=4, confirm_passed=True):
        self.calls = []
        self.goto_status, self.confirm_passed = goto_status, confirm_passed

    def goto(self, car, x, y, yaw, timeout_s, write):
        self.calls.append(("goto", car, x, y, yaw, timeout_s))
        return {"car": car, "goal": {"x": x, "y": y, "yaw": yaw}, "status": self.goto_status, "seconds": 1.0,
                "map": {"x": x, "y": y, "yaw": yaw, "age_s": 0.1}}

    def confirm(self, car, timeout_s, write):
        self.calls.append(("confirm", car, timeout_s))
        return {"car": car, "passed": self.confirm_passed, "states": 3, "track": {"ok": self.confirm_passed}}


class NoRead:
    def readline(self):
        raise AssertionError("stdin was read where no MOTION REQUEST belongs")


@pytest.fixture
def sends(monkeypatch):
    s = Sends()
    monkeypatch.setattr(operator_tools, "send_goto", s.goto)
    monkeypatch.setattr(operator_tools, "send_confirm", s.confirm)
    return s


def call(argv, environ, stdin=None):
    lines = []
    rc = operator_tools.main(argv, environ=environ, stdin=stdin or io.StringIO(""), write=lines.append)
    return rc, lines


GOTO = ["goto", "1.5", "2.0", "0.5", "--car", "lidar_01"]
CONFIRM = ["confirm", "--car", "gripper_01"]


# ------------------------------------------------------------------------------------------- bad cases


def test_bad_the_tool_never_reads_emulator_truth():
    src = TOOL.read_text()
    for word in ("emu_ctl", "a6_probe", "hive_car_emulator", '"truth"', "emulator_control_domain_id"):
        assert word not in src, word


@pytest.mark.parametrize("domain", ["", "99", "44"])
@pytest.mark.parametrize("argv", [GOTO, ["confirm", "--car", "lidar_01"]])
def test_bad_a_move_outside_the_cars_own_domain_is_refused(sends, tmp_path, domain, argv):
    env = {"HIVE_FLEET": "laptop"} if domain == "" else {"HIVE_FLEET": "laptop", "ROS_DOMAIN_ID": domain}
    rc, lines = call(["--root", str(scratch_root(tmp_path)), *argv], env, NoRead())
    assert rc == 1
    assert "REFUSED" in lines[-1] and "lidar_01's domain is 43" in lines[-1]
    assert "ros_env.sh lidar_01" in lines[-1]
    assert sends.calls == []


def test_bad_a_placeholder_car_is_refused(sends, tmp_path):
    root = scratch_root(tmp_path)  # B1: the real desktop fleet has its three cars filled; one is made a placeholder
    doc = yaml.safe_load((root / "fleet.desktop.yaml").read_text())
    next(robot for robot in doc["robots"] if robot["id"] == "lidar_01").update(ip=None, placeholder=True)
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    rc, lines = call(["--root", str(root), *GOTO], {"HIVE_FLEET": "desktop", "ROS_DOMAIN_ID": "43"}, NoRead())
    assert rc == 1 and "placeholder" in lines[-1]
    assert sends.calls == []


def test_bad_no_profile_is_refused(sends, tmp_path):
    rc, lines = call(["--root", str(scratch_root(tmp_path)), *GOTO], {"ROS_DOMAIN_ID": "43"}, NoRead())
    assert rc == 1 and "HIVE_FLEET" in lines[-1]
    assert sends.calls == []


@pytest.mark.parametrize("answer", ["", "no\n", "Go\n", "go now\n", " go\n"])
@pytest.mark.parametrize("argv,domain", [(GOTO, "43"), (CONFIRM, "44")])
def test_bad_desktop_without_the_go_line_sends_nothing(sends, tmp_path, answer, argv, domain):
    rc, lines = call(["--root", str(scratch_root(tmp_path)), *argv], {"HIVE_FLEET": "desktop", "ROS_DOMAIN_ID": domain},
                     io.StringIO(answer))
    assert rc == 1
    assert lines[0].startswith("MOTION REQUEST: ")
    assert "aborted, nothing was sent" in lines[-1]
    assert sends.calls == []


def test_bad_a_confirm_move_above_the_cap_is_refused(sends, tmp_path, monkeypatch):
    real = operator_tools.car_params.resolve

    def slow_body(root, car, profile, *, fence=True):
        params = real(root, car, profile, fence=fence)
        return {**params, "caps": {**params["caps"], "v_max_mps": 0.2}}

    monkeypatch.setattr(operator_tools.car_params, "resolve", slow_body)
    rc, lines = call(["--root", str(scratch_root(tmp_path)), *CONFIRM], {"HIVE_FLEET": "laptop", "ROS_DOMAIN_ID": "44"},
                     NoRead())
    assert rc == 1 and "above the body's cap v_max_mps 0.2" in lines[-1]
    assert sends.calls == []


@pytest.mark.parametrize("argv", [["goto", "nan", "0", "0", "--car", "lidar_01"],
                                  ["goto", "0", "inf", "0", "--car", "lidar_01"],
                                  ["confirm", "--car", "gripper_01", "--timeout", "0"],
                                  ["wait-loc", "--ok", "true", "--timeout", "-1"]])
def test_bad_usage_is_refused_before_anything(sends, argv):
    assert operator_tools.main(argv, environ={}, stdin=NoRead(), write=print) == 2
    assert sends.calls == []


def test_bad_a_track_confirmed_before_the_move_is_not_this_moves_verdict():
    seen = [(1.0, {"ok": True, "confirmed": True}), (2.0, {"ok": False, "confirmed": False, "reason": "unconfirmed"})]
    assert operator_tools.confirm_verdict(seen, 1.5) == (False, seen[1][1], 1)
    assert operator_tools.confirm_verdict(seen, 5.0) == (False, None, 0)


def test_bad_confirmed_but_not_ok_is_no_pass():
    seen = [(2.0, {"ok": False, "confirmed": True, "reason": "sigma"})]
    assert operator_tools.confirm_verdict(seen, 1.0) == (False, seen[0][1], 1)


# ------------------------------------------------------------------------------------------- allowed


def test_desktop_go_sends_one_goal_after_the_motion_request(sends, tmp_path):
    out = tmp_path / "goto.json"
    rc, lines = call(["--root", str(scratch_root(tmp_path)), *GOTO, "--out", str(out)],
                     {"HIVE_FLEET": "desktop", "ROS_DOMAIN_ID": "43"}, io.StringIO("go\n"))
    assert rc == 0
    assert lines[0].startswith("MOTION REQUEST: lidar_01 goto 0.30 m/s 90 s (one NavigateToPose goal")
    assert "x 1.5 y 2 yaw 0.5" in lines[0]
    assert sends.calls == [("goto", "lidar_01", 1.5, 2.0, 0.5, 90.0)]
    assert lines[-1].startswith("goto {") and "truth" not in lines[-1]
    assert '"status": 4' in out.read_text()


def test_desktop_go_sends_one_confirm_move(sends, tmp_path):
    rc, lines = call(["--root", str(scratch_root(tmp_path)), *CONFIRM], {"HIVE_FLEET": "desktop", "ROS_DOMAIN_ID": "44"},
                     io.StringIO("go\r\n"))
    assert rc == 0
    assert lines[0] == ("MOTION REQUEST: gripper_01 confirm 0.30 m/s 0.3 s (one timed move straight ahead at 0.25 m/s "
                        "for 0.3 s through the guard on /hive/cmd_vel_timed, about 0.075 m; the body's cap v_max_mps "
                        "is 0.3)")
    assert sends.calls == [("confirm", "gripper_01", 12.0)]


def test_laptop_moves_an_emulated_car_without_asking(sends, tmp_path):
    root = str(scratch_root(tmp_path))
    rc, lines = call(["--root", root, *GOTO], {"HIVE_FLEET": "laptop", "ROS_DOMAIN_ID": "43"}, NoRead())
    assert rc == 0 and not any(line.startswith("MOTION REQUEST") for line in lines)
    rc, lines = call(["--root", root, *CONFIRM], {"HIVE_FLEET": "laptop", "ROS_DOMAIN_ID": "44"}, NoRead())
    assert rc == 0
    assert [c[0] for c in sends.calls] == ["goto", "confirm"]


def test_a_failed_goal_or_confirm_exits_1(monkeypatch, tmp_path):
    s = Sends(goto_status=6, confirm_passed=False)
    monkeypatch.setattr(operator_tools, "send_goto", s.goto)
    monkeypatch.setattr(operator_tools, "send_confirm", s.confirm)
    root = str(scratch_root(tmp_path))
    assert call(["--root", root, *GOTO], {"HIVE_FLEET": "laptop", "ROS_DOMAIN_ID": "43"}, NoRead())[0] == 1
    assert call(["--root", root, *CONFIRM], {"HIVE_FLEET": "laptop", "ROS_DOMAIN_ID": "44"}, NoRead())[0] == 1


def test_confirm_passes_on_the_first_confirmed_ok_state_after_the_move():
    seen = [(0.5, {"ok": False, "confirmed": False}), (1.2, {"ok": False, "confirmed": False}),
            (1.4, {"ok": True, "confirmed": True, "epoch": 3}), (1.6, {"ok": False, "confirmed": True})]
    assert operator_tools.confirm_verdict(seen, 1.0) == (True, seen[2][1], 3)


@pytest.mark.parametrize("argv,domain", [(GOTO, "43"), (CONFIRM, "44")])
def test_cli_on_a_desktop_prints_the_request_and_waits_for_go(tmp_path, argv, domain):
    """The real command line: it prints the request and blocks on stdin; end of input aborts with nothing sent."""
    env = {**os.environ, "HIVE_FLEET": "desktop", "ROS_DOMAIN_ID": domain, "PYTHONUNBUFFERED": "1"}
    proc = subprocess.Popen([sys.executable, str(TOOL), "--root", str(scratch_root(tmp_path)), *argv], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = queue.Queue()
    reader = threading.Thread(target=lambda: [lines.put(line) for line in proc.stdout], daemon=True)
    reader.start()
    try:
        got = [lines.get(timeout=30), lines.get(timeout=30)]
        print("".join(got))
        assert got[0].startswith("MOTION REQUEST: ")
        assert got[1].startswith("type go")
        time.sleep(1.0)
        assert proc.poll() is None, "it did not wait for the go line"
        proc.stdin.close()
        assert proc.wait(timeout=15) == 1
        reader.join(timeout=5)
        rest = []
        while not lines.empty():
            rest.append(lines.get())
        assert "aborted, nothing was sent" in "".join(rest)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


# ------------------------------------------------------------------------------------------- route window (from a10)


def test_route_window_refuses_nothing_and_a_full_circle():
    with pytest.raises(ValueError):
        operator_tools.route_window([], (0.0, 0.0, 0.0))
    ring = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in range(0, 360, 10)]
    with pytest.raises(ValueError, match="no window"):
        operator_tools.route_window(ring, (0.0, 0.0, 0.0))


def test_route_window_is_in_the_laser_frame_not_the_map():
    # a point due east of a laser that faces north is at -90 deg in the scan, not at 0
    b0, b1, _, _ = operator_tools.route_window([(1.0, 0.0)], (0.0, 0.0, math.pi / 2), margin_deg=5.0)
    assert (b0, b1) == (-95.0, -85.0)


def test_route_window_holds_every_point_with_margins():
    got = operator_tools.route_window([(1.0, 0.0), (1.0, 1.0)], (0.0, 0.0, 0.0), margin_deg=10.0, range_margin=0.3)
    assert got == (-10.0, 55.0, 0.7, round(math.sqrt(2) + 0.3, 2))


def test_route_window_wraps_through_180_as_teach_reads_it():
    # bearings 174.3 and -174.3: the short arc crosses 180, so FROM > TO (teach route wraps the window)
    b0, b1, _, _ = operator_tools.route_window([(-1.0, 0.1), (-1.0, -0.1)], (0.0, 0.0, 0.0), margin_deg=10.0)
    assert (b0, b1) == (164.3, -164.3)
    assert b0 > b1


def test_between_zones_drops_a_point_inside_a_zone_or_its_buffer():
    # bad cases first: the carrier's spot inside the from zone, and one 0.2 m past its edge, are not the corridor
    from_zone, to_zone = (0.0, 0.0, 1.0, 1.0), (3.0, 3.0, 4.0, 4.0)
    got = operator_tools.between_zones([(0.5, 0.5), (1.2, 0.5), (2.0, 0.5), (2.5, 0.5), (3.5, 3.5)],
                                       [from_zone, to_zone], 0.3)
    assert (0.5, 0.5) not in got and (1.2, 0.5) not in got and (3.5, 3.5) not in got


def test_between_zones_keeps_the_corridor_between_the_buffers_in_order():
    pts = [(0.5, 0.5), (1.31, 0.5), (2.0, 0.5), (2.69, 0.5), (3.5, 0.5)]
    got = operator_tools.between_zones(pts, [(0.0, 0.0, 1.0, 1.0), (3.0, 0.0, 4.0, 1.0)], 0.3)
    assert got == [(1.31, 0.5), (2.0, 0.5), (2.69, 0.5)]
    assert pts[0] == (0.5, 0.5) and len(pts) == 5  # the input is not changed


def test_between_zones_refuses_a_route_with_no_corridor_left():
    with pytest.raises(ValueError, match="between"):
        operator_tools.between_zones([(0.5, 0.5), (1.1, 0.5)], [(0.0, 0.0, 1.0, 1.0)], 0.3)


def test_between_zones_refuses_a_negative_buffer():
    with pytest.raises(ValueError, match="buffer"):
        operator_tools.between_zones([(2.0, 0.5), (2.5, 0.5)], [(0.0, 0.0, 1.0, 1.0)], -0.1)


def test_route_window_never_starts_inside_the_observer():
    _, _, d0, _ = operator_tools.route_window([(0.2, 0.0), (1.0, 0.0)], (0.0, 0.0, 0.0), range_margin=0.3)
    assert d0 == operator_tools.MIN_RANGE_M


class _Msg:
    def __init__(self, data):
        self.data = data


@pytest.mark.parametrize("data,want", [("not json", {"raw": "not json"}), ("[1, 2]", {"raw": [1, 2]}),
                                       ('{"ok": true, "epoch": 3}', {"ok": True, "epoch": 3})])
def test_string_json_never_raises(data, want):
    assert operator_tools.string_json(_Msg(data)) == want
