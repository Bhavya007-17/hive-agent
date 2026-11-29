"""scripts/a11_probe.py fault-on-close: the close detection on synthetic truth samples (a gripper already closed
never fires; one seen open then commanded closed does) and the fault it starts, through a fake control client."""
import json

import pytest

import a11_probe

CAR, CAMERA = "grip_x", "cam_x"


def sample(t, target_open, open_=None, car=CAR, gripper=True):
    g = {"open": target_open if open_ is None else open_, "target_open": target_open, "holding": None}
    return {"schema": "hive.emulator-truth.v1", "t": t, "blocks": {}, "obstacles": [],
            "cars": {car: {"x": 0.0, "y": 0.0, "yaw": 0.0, "gripper": g if gripper else None},
                     CAMERA: {"x": 1.0, "y": 1.0, "yaw": 0.0, "gripper": None}}}


def test_commanded_open_reads_target_open_and_refuses_a_car_without_a_gripper():
    assert a11_probe.commanded_open(sample(0.0, True), CAR) is True
    assert a11_probe.commanded_open(sample(0.0, False, open_=True), CAR) is False  # commanded, not yet moved
    assert a11_probe.commanded_open(sample(0.0, True), CAMERA) is None
    assert a11_probe.commanded_open(sample(0.0, True), "nobody") is None
    assert a11_probe.commanded_open(sample(0.0, True, gripper=False), CAR) is None


def test_a_gripper_already_closed_never_fires():
    assert a11_probe.first_close([sample(t, False) for t in (0.0, 0.1, 0.2)], CAR) is None


def test_a_gripper_that_stays_open_never_fires():
    assert a11_probe.first_close([sample(t, True) for t in (0.0, 0.1, 0.2)], CAR) is None


def test_the_close_fires_on_the_first_closed_sample_after_open():
    samples = [sample(0.0, False), sample(0.1, True), sample(0.2, True), sample(0.3, False, open_=True),
               sample(0.4, False)]
    armed, close = a11_probe.first_close(samples, CAR)
    assert (armed["t"], close["t"]) == (0.1, 0.3)


def test_first_close_stops_reading_at_the_close():
    seen = []

    def gen():
        for s in [sample(0.0, True), sample(0.1, False), sample(0.2, True)]:
            seen.append(s["t"])
            yield s
    a11_probe.first_close(gen(), CAR)
    assert seen == [0.0, 0.1]


class FakeControl:
    def __init__(self, samples):
        self.samples, self.calls, self.closed_stream = samples, [], False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def stream(self, duration_s, hz):
        self.stream_args = (duration_s, hz)
        try:
            yield from self.samples
        finally:
            self.closed_stream = True

    def call(self, op, **args):
        assert self.closed_stream, "the fault must be started after the truth stream is closed"
        self.calls.append((op, args))
        return {"ok": True, "op": op}


def run(tmp_path, samples, *extra):
    control = FakeControl(samples)
    out = tmp_path / "f.json"
    code = a11_probe.main(["fault-on-close", "--car", CAR, "--camera", CAMERA, "--duration", "30",
                           "--timeout", "120", "--out", str(out), "--domain", "9", *extra],
                          connect=lambda domain, timeout: control)
    return code, control, json.loads(out.read_text(encoding="utf-8"))


def test_fault_on_close_starts_camera_blackout_after_the_close(tmp_path):
    code, control, rec = run(tmp_path, [sample(0.0, True), sample(0.5, False, open_=True)])
    assert code == 0
    assert control.calls == [("fault", {"name": "camera_blackout", "car": CAMERA, "duration_s": 30.0})]
    assert rec["status"] == "fired" and rec["close"]["t"] == 0.5 and rec["armed"]["t"] == 0.0
    assert rec["fault"]["wall"] >= rec["close"]["wall"] and rec["fault"]["reply"] == {"ok": True, "op": "fault"}
    assert rec["close"]["gripper"]["target_open"] is False and rec["camera"] == CAMERA and rec["car"] == CAR


def test_no_close_starts_no_fault_and_fails(tmp_path):
    code, control, rec = run(tmp_path, [sample(0.0, True), sample(0.5, True)])
    assert code == 1 and control.calls == [] and rec["status"] == "no_close"


def test_a_closed_start_starts_no_fault(tmp_path):
    code, control, rec = run(tmp_path, [sample(0.0, False), sample(0.5, False)])
    assert code == 1 and control.calls == [] and rec["status"] == "no_close"


def test_a_car_without_a_gripper_is_refused(tmp_path):
    control = FakeControl([sample(0.0, True)])
    out = tmp_path / "f.json"
    code = a11_probe.main(["fault-on-close", "--car", CAMERA, "--camera", CAMERA, "--out", str(out),
                           "--domain", "9"], connect=lambda domain, timeout: control)
    assert code == 1 and control.calls == []
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "no_gripper"


@pytest.mark.parametrize("argv", [["fault-on-close", "--camera", CAMERA, "--out", "x"],
                                  ["fault-on-close", "--car", CAR, "--out", "x"],
                                  ["fault-on-close", "--car", CAR, "--camera", CAMERA, "--out", "x",
                                   "--duration", "0"]])
def test_usage(argv):
    with pytest.raises(SystemExit) as exc:
        a11_probe.main(argv, connect=lambda d, t: None)
    assert exc.value.code == 2
