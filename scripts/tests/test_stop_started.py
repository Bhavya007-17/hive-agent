"""The `stop_started` function of the start scripts, run on its own (it stops only the processes this test starts).

Regression (2026-11-18): when a start failed right after `setsid ... &`, stop_started looked for each child's
process group before the child had called setsid(); finding none, it sent nothing, and the children lived on as
orphans (a failed fleet_up.sh left the emulator world and three rosbridges running).
"""
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1]


def stop_started(script):
    text = (SCRIPTS / script).read_text(encoding="utf-8")
    start = text.index("stop_started() {")
    return text[start:text.index("\n}\n", start) + 3]


def run(script, starts):
    snippet = f"""
say() {{ :; }}
CARS_STARTED=0
EMUS_STARTED=0
HERE=/nonexistent
{stop_started(script)}
STARTED=""
{starts}
ALL="$STARTED"
stop_started
sleep 0.5
pids=""
for entry in $ALL; do pids="$pids ${{entry%%:*}}"; done
alive=""
for pid in $pids; do kill -0 "$pid" 2>/dev/null && alive="$alive $pid"; done
for pid in $pids; do kill -KILL -- "-$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null; done
echo "alive=[${{alive# }}]"
"""
    result = subprocess.run(["bash", "-c", snippet], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


# A child that ends on SIGINT like the real ones (an `&` job of a script starts with SIGINT ignored; Python's
# default handler is installed again here, as ros2 launch and the agent install their own).
CHILD = """setsid python3 -c 'import signal, time; signal.signal(signal.SIGINT, signal.default_int_handler); \
time.sleep(30)' >/dev/null 2>&1 &"""


def starts(count):
    return "\n".join(f'{CHILD}\nSTARTED="$STARTED $!:proc{i}"' for i in range(count))


@pytest.mark.parametrize("script", ["emulators_up.sh", "car_stack_up.sh", "fleet_up.sh"])
def test_stop_started_stops_children_that_have_not_made_their_group_yet(script):
    assert run(script, starts(4)) == "alive=[]"


@pytest.mark.parametrize("script", ["emulators_up.sh", "car_stack_up.sh", "fleet_up.sh"])
def test_stop_started_stops_children_that_run(script):
    assert run(script, starts(2) + "\nsleep 1") == "alive=[]"
