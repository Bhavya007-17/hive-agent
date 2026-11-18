"""Tests for scripts/emulators_up.sh and scripts/emulators_down.sh: only the paths that start and stop nothing.

Starting the emulated cars for real (domains and ports of fleet.laptop.yaml) is the phase's self-check, not
a unit test, and a test must never stop emulators somebody else started: emulators_down.sh is only run
with a usage error here, which exits before it reads its state file.
"""
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
UP = REPO / "scripts" / "emulators_up.sh"
DOWN = REPO / "scripts" / "emulators_down.sh"

pytestmark = pytest.mark.skipif(not Path("/opt/ros/jazzy/setup.bash").is_file(),
                                reason="ROS 2 Jazzy is not installed: the scripts source it")


def run(script, *args, **env):
    return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, timeout=120,
                          env={**os.environ, **env})


def run_dirs():
    return sorted(p.name for p in (REPO / "runs" / "emulators").glob("*")) if (REPO / "runs" / "emulators").is_dir() \
        else []


def test_up_refuses_the_desktop_profile_without_the_regression_flag():
    before = run_dirs()
    result = run(UP, HIVE_FLEET="desktop")
    print(result.stdout)
    assert result.returncode == 1
    assert "REFUSED: profile desktop" in result.stdout and "--regression-on-desktop" in result.stdout
    assert result.stdout.splitlines()[-1] == "EMULATORS: FAIL"
    assert run_dirs() == before  # refused before a config was written or anything was started


def test_up_refuses_an_unresolvable_profile():
    result = run(UP, HIVE_FLEET="garage")
    print(result.stdout)
    assert result.returncode == 1 and "fleet profile not resolvable" in result.stdout
    assert result.stdout.splitlines()[-1] == "EMULATORS: FAIL"


@pytest.mark.parametrize("script, args", [(UP, ["--frobnicate"]), (UP, ["now"]), (DOWN, ["now"])])
def test_usage_errors_exit_2(script, args):
    result = run(script, *args)
    assert result.returncode == 2 and "usage:" in result.stderr


def start_check_line():
    """The line of emulators_up.sh that decides, while starting, that a started process exited."""
    lines = [line.strip() for line in UP.read_text(encoding="utf-8").splitlines() if "|| died=" in line]
    assert len(lines) == 1, lines
    return lines[0]


def run_start_check(starts):
    """Run emulators_up.sh's start check right after `starts` (bash that fills STARTED); the died text."""
    snippet = f"""
STARTED=""
{starts}
died=""
for entry in $STARTED; do
  {start_check_line()}
done
for entry in $STARTED; do kill -- "-${{entry%%:*}}" 2>/dev/null; kill "${{entry%%:*}}" 2>/dev/null; done
echo "died=[$died]"
"""
    result = subprocess.run(["bash", "-c", snippet], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().removeprefix("died=[").removesuffix("]")


def test_start_check_keeps_a_process_that_has_not_made_its_group_yet():
    # Regression (2026-11-18, fleet_up.sh): the check ran right after `setsid ... &`, before the child had
    # called setsid(), so the group did not exist yet and a live rosbridge was reported "exited during start".
    starts = "\n".join(f'setsid sleep 5 >/dev/null 2>&1 &\nSTARTED="$STARTED $!:proc{i}"' for i in range(4))
    assert run_start_check(starts) == ""


def test_start_check_reports_a_process_that_exited():
    starts = 'setsid sleep 5 >/dev/null 2>&1 &\nSTARTED="$STARTED $!:alive"\n' \
             'setsid true >/dev/null 2>&1 &\ngone=$!\nwait "$gone"\nSTARTED="$STARTED $gone:gone"'
    assert run_start_check(starts).startswith("gone (process group ")


@pytest.mark.parametrize("script", [UP, DOWN])
def test_scripts_are_executable_bash_that_says_emulated(script):
    text = script.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n") and os.access(script, os.X_OK)
    assert "not hardware" in text
    assert subprocess.run(["bash", "-n", str(script)], capture_output=True).returncode == 0
