"""hive_agent.act.agenticros against the REAL AgenticROS server, started with a generated laptop config.

Skipped unless the built server (agenticros/build.sh), a generated config (scripts/gen_agenticros_config.py) and node
on PATH exist. Needs no ROS: start() checks with tools that need no transport. With no rosbridge running, a publish
must fail with one of the two codes inside its timeout (on this machine a connect to a closed local port is dropped,
not refused). When something listens on the config's rosbridge port, the publish test is skipped: the publish would
reach whatever runs there. The robot id is read from the config file.
"""
import json
import os
import shutil
import socket
import time
from pathlib import Path
from urllib.parse import urlparse

import anyio
import pytest

from hive_agent.act import agenticros as ar

REPO = Path(__file__).resolve().parents[2]
AGENTICROS_HOME = Path(os.environ.get("AGENTICROS_HOME", str(Path.home() / ".hive-agenticros")))
SERVER_JS = AGENTICROS_HOME / "synapse" / "packages" / "synapse-claude-code" / "dist" / "index.js"
CONFIGS = REPO / "agenticros" / "configs" / "laptop"
TIMEOUTS = ar.Timeouts(publish=15.0)
ZERO_TWIST = {"linear": {"x": 0.0, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.0}}
BASE_BYPASS = {"drive_base", "find_object", "follow_person", "follow_me_start", "follow_me_stop"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def car(tmp_path):
    """(rosbridge url, client) for the first generated laptop config, or a skip that says what is missing."""
    if not SERVER_JS.is_file():
        pytest.skip(f"no built AgenticROS server at {SERVER_JS}: run agenticros/build.sh")
    configs = sorted(CONFIGS.glob("*.json"))
    if not configs:
        pytest.skip(f"no generated config in {CONFIGS}: run scripts/gen_agenticros_config.py")
    if shutil.which("node") is None:
        pytest.skip("node is not on PATH: source ~/.nvm/nvm.sh before running this test")
    doc = json.loads(configs[0].read_text())
    spec = ar.server_spec(SERVER_JS, configs[0], REPO, os.environ)
    client = ar.AgenticRos(
        doc["robots"][0]["id"], spec, log_path=tmp_path / "logs" / "calls.jsonl",
        publish_allowlist=ar.publish_allowlist_for(None, None), timeouts=TIMEOUTS,
    )
    return doc["rosbridge"]["url"], client


def listening(url, timeout_s=1.0):
    """True when something accepts a TCP connection on the url's host and port within timeout_s."""
    parsed = urlparse(url)
    try:
        with socket.create_connection((parsed.hostname, parsed.port), timeout=timeout_s):
            return True
    except OSError:
        return False


def gone(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return True
    return state in ("Z", "X")


async def gone_within(pid, timeout_s):
    with anyio.move_on_after(timeout_s):
        while not gone(pid):
            await anyio.sleep(0.05)
    return gone(pid)


@pytest.mark.anyio
async def test_the_real_server_passes_the_start_checks_and_advertises_no_base_bypass(car):
    _, client = car
    async with client:
        pid = client.pid
        assert pid is not None and not gone(pid)
        ids = [capability.id for capability in await client.capabilities()]
    print(f"advertised: {ids}")
    assert ids and not set(ids) & BASE_BYPASS
    assert await gone_within(pid, 10.0), f"server {pid} still runs after aclose()"


@pytest.mark.anyio
async def test_a_publish_with_no_rosbridge_fails_with_one_of_the_two_codes_inside_its_timeout(car):
    url, client = car
    if listening(url):
        pytest.skip(f"something listens on {url}: the publish would reach it")
    async with client:
        pid = client.pid
        started = time.monotonic()
        with pytest.raises(ar.AgenticRosError) as info:
            await client.publish(ar.GUARD_DIRECT_TOPIC, ar.GUARD_DIRECT_TYPE, ZERO_TWIST)
        elapsed = time.monotonic() - started
    print(f"publish failed after {elapsed:.1f} s: {info.value}")
    assert info.value.code in (ar.SERVICE_UNAVAILABLE, ar.COMMAND_EXPIRED), str(info.value)
    assert elapsed <= TIMEOUTS.publish + 2.0
    assert await gone_within(pid, 10.0), f"server {pid} still runs after aclose()"
