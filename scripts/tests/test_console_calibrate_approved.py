"""B4 desktop gate, 2026-12-05: the agent console's MISSION REQUEST already names the self-calibration ("self-calibration,
then find_object ...") and the person's "go" covers it. The console ran scripts/calibrate.py --if-due with the console's
own stdin, calibrate.py printed a second MISSION REQUEST into its log and waited for a "go" that the console's stdin
reader thread had already taken: the calibration hung, and the typed "go" became a new goal. Now the console runs it
with --approved and no stdin, and calibrate.py --approved asks no second time."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent_console as ac  # noqa: E402
import calibrate  # noqa: E402


def test_the_console_runs_the_calibration_approved_and_without_stdin(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["kw"] = cmd, kw
        kw["stdout"].write("CALIBRATION: WRITTEN\n")
        kw["stdout"].flush()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ac.subprocess, "run", fake_run)
    said = []
    assert ac.calibrate_if_due("robot_x", said.append, tmp_path / "step") is True
    assert "--approved" in seen["cmd"] and "--if-due" in seen["cmd"]
    assert seen["kw"].get("stdin") is subprocess.DEVNULL
    assert any("CALIBRATION: WRITTEN" in s for s in said)


def test_calibrate_approved_reaches_run_and_plain_does_not(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv(calibrate.ENV_MARK, "robot_x")
    monkeypatch.setattr(calibrate.fleet, "resolve_profile", lambda env, path: "desktop")
    monkeypatch.setattr(calibrate, "behavior_config", lambda root, rid, prof: {"calibrated": False, "due": "old"})
    monkeypatch.setattr(calibrate, "run", lambda root, rid, prof, approved=False: calls.append(approved) or 0)
    assert calibrate.main(["robot_x", "--root", str(tmp_path), "--approved"]) == 0
    assert calibrate.main(["robot_x", "--root", str(tmp_path)]) == 0
    assert calls == [True, False]
