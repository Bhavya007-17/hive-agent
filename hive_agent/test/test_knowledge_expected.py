"""knowledge/expected/lid-bot-ws.yaml is the extractor's test (Phase A3 method step 2).

The expected list was written by reading lid-bot-ws at 87ba556 before the extractor existed. Every entry must be
extracted with exactly that value (type included), class, file, line range and method. The extractor may find
more facts; it may not find these differently. The comparator is falsified first on hand-made wrong facts.

The checkout is the per-robot cache written by knowledge/fetch.py (not in git); the test skips when it is absent.
"""
import subprocess
from pathlib import Path

import pytest
import yaml

from hive_agent.knowledge import extract
from hive_agent.knowledge.facts import fact_problems

REPO = Path(__file__).resolve().parents[2]
EXPECTED_FILE = REPO / "knowledge" / "expected" / "lid-bot-ws.yaml"
EXPECTED = yaml.safe_load(EXPECTED_FILE.read_text(encoding="utf-8"))


def _owner_and_pin():
    """(robot id, fleet repo entry) of the robot whose fleet.laptop.yaml repos list the expected repo."""
    fleet = yaml.safe_load((REPO / "fleet.laptop.yaml").read_text(encoding="utf-8"))
    for robot in fleet["robots"]:
        for repo in robot.get("repos") or []:
            if repo["name"] == EXPECTED["repo"]:
                return robot["id"], repo
    raise AssertionError(f"no robot of fleet.laptop.yaml lists repo {EXPECTED['repo']!r}")


def _checkout():
    robot_id, repo = _owner_and_pin()
    path = REPO / "knowledge" / "cache" / robot_id / repo["name"]
    if not path.is_dir():
        pytest.skip(f"{path} absent (not in git): run knowledge/fetch.py first")
    return path


@pytest.fixture(scope="module")
def facts():
    path = _checkout()
    found, _gaps = extract.extract_repo(path, EXPECTED["repo"], EXPECTED["commit"])
    return found


def _same(a, b):
    """Equal with equal types, element by element for lists (bool is not int, int is not float)."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def mismatch(entry, fact):
    """None when `fact` is exactly the expected `entry`, else the first difference."""
    if fact is None:
        return "not extracted"
    src = fact["source"]
    checks = [
        ("value", entry["value"], fact["value"]),
        ("class", entry["class"], fact["class"]),
        ("repo", EXPECTED["repo"], src["repo"]),
        ("commit", EXPECTED["commit"], src["commit"]),
        ("path", entry["path"], src["path"]),
        ("lines", list(entry["lines"]), [src["line_start"], src["line_end"]]),
        ("method", entry["method"], src["method"]),
    ]
    for what, want, got in checks:
        if not _same(want, got):
            return f"{what}: expected {want!r}, extracted {got!r}"
    return None


# ---------------------------------------------------------------- the comparator rejects wrong facts (first)


def _good_fact(entry):
    return {"key": entry["key"], "value": entry["value"], "class": entry["class"],
            "source": {"repo": EXPECTED["repo"], "commit": EXPECTED["commit"], "path": entry["path"],
                       "line_start": entry["lines"][0], "line_end": entry["lines"][1], "method": entry["method"]}}


def _entry(key):
    return next(e for e in EXPECTED["facts"] if e["key"] == key)


WHEEL = "ros.motor_commands.callback.cmd_vel_callback.const.wheel_base"
QOS = "ros.motor_commands.sub.cmd_vel.qos_depth"
STOP = "ino.motor_logic.loop.time_based_stop"
READS = "ros.motor_commands.callback.cmd_vel_callback.reads"


def _with(fact, **changes):
    source = {**fact["source"], **changes.pop("source", {})}
    return {**fact, **changes, "source": source}


BAD = [
    pytest.param(WHEEL, lambda f: _with(f, value=0.25), "value", id="wheel_base_0.25"),
    pytest.param(QOS, lambda f: _with(f, value=10.0), "value", id="int_as_float"),
    pytest.param(STOP, lambda f: _with(f, value=0), "value", id="bool_as_int"),
    pytest.param(STOP, lambda f: _with(f, **{"class": "declared"}), "class", id="inferred_as_declared"),
    pytest.param(READS, lambda f: _with(f, value=list(reversed(f["value"]))), "value", id="list_order"),
    pytest.param(WHEEL, lambda f: _with(f, source={"line_start": 31}), "lines", id="wrong_line"),
    pytest.param(WHEEL, lambda f: _with(f, source={"method": "regex"}), "method", id="wrong_method"),
    pytest.param(WHEEL, lambda f: _with(f, source={"path": "src/esp_bridge/setup.py"}), "path", id="wrong_path"),
    pytest.param(WHEEL, lambda f: _with(f, source={"commit": "0" * 40}), "commit", id="wrong_commit"),
    pytest.param(WHEEL, lambda f: None, "not extracted", id="missing"),
]


@pytest.mark.parametrize("key, spoil, expect", BAD)
def test_comparator_rejects_a_wrong_fact(key, spoil, expect):
    entry = _entry(key)
    assert mismatch(entry, _good_fact(entry)) is None  # the unspoiled fact is a valid control
    reason = mismatch(entry, spoil(_good_fact(entry)))
    print(f"REJECTED {key}: {reason}")
    assert reason is not None and reason.startswith(expect)


# ---------------------------------------------------------------- the real checkout


def test_expected_list_is_pinned_to_the_fleet_commit_and_the_cache_head():
    _robot_id, repo = _owner_and_pin()
    assert EXPECTED["schema"] == "hive.expected-facts.v1"
    assert EXPECTED["commit"] == repo["commit"]
    head = subprocess.run(["git", "-C", str(_checkout()), "rev-parse", "HEAD"], capture_output=True, text=True,
                          timeout=30, check=True).stdout.strip()
    assert head == EXPECTED["commit"]


@pytest.mark.parametrize("entry", EXPECTED["facts"], ids=[e["key"] for e in EXPECTED["facts"]])
def test_expected_fact_is_extracted_exactly(facts, entry):
    by_key = {f["key"]: f for f in facts}
    assert mismatch(entry, by_key.get(entry["key"])) is None, mismatch(entry, by_key.get(entry["key"]))


def test_every_extracted_fact_satisfies_the_contract(facts):
    problems = [(f["key"], p) for f in facts for p in fact_problems(f)]
    assert problems == []
    keys = [f["key"] for f in facts]
    assert len(keys) == len(set(keys)), "fact keys must be unique within a repo (@<line> suffix)"
