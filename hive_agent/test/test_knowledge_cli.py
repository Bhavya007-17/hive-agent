"""The knowledge CLI (`python -m hive_agent.knowledge.cli`, scripts/hive-agent, console script hive-agent).

Falsification first: `index` REFUSES a cache whose HEAD is not the fleet pin, `facts` and `ask` REFUSE a missing or
stale index (exit 1), bad usage exits 2; only then are the tables and answers checked. Exit status: 0 ok,
1 refused, 2 usage.
"""
import os
import subprocess
from pathlib import Path

import pytest

from hive_agent.knowledge import cli

from test_knowledge_fixtures import make_root, read_json, set_fleet_commit

REPO = Path(__file__).resolve().parents[2]
WRAPPER = REPO / "scripts" / "hive-agent"
LAPTOP = {"HIVE_FLEET": "laptop"}
CITE = "rover-code:src/bridge_pkg/bridge_pkg/bridge.py:11"


def run(capsys, *argv, environ=LAPTOP):
    code = cli.main(list(argv), environ=dict(environ))
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def rc(tmp_path):
    root, _source, commits = make_root(tmp_path, with_second_commit=True)
    return root, commits


@pytest.fixture
def root(rc):
    return rc[0]


# ---------------------------------------------------------------- refusals and usage errors


def test_index_refuses_a_cache_that_is_not_at_the_pin(rc, capsys):
    root, commits = rc
    set_fleet_commit(root, "rover_a", "rover-code", commits[1])
    code, out, err = run(capsys, "--root", str(root), "index", "rover_a")
    print(err)
    assert code == 1 and commits[0] in err and commits[1] in err
    assert not (root / "knowledge" / "index" / "rover_a.json").exists()


def test_facts_and_ask_refuse_a_missing_index(root, capsys):
    for argv in (("facts", "rover_a"), ("ask", "rover_a", "serial baud")):
        code, out, err = run(capsys, "--root", str(root), *argv)
        assert code == 1 and "no index" in err and out == ""


def test_facts_and_ask_refuse_a_stale_index(rc, capsys):
    root, commits = rc
    assert run(capsys, "--root", str(root), "index", "rover_a")[0] == 0
    set_fleet_commit(root, "rover_a", "rover-code", commits[1])
    for argv in (("facts", "rover_a"), ("ask", "rover_a", "serial baud")):
        code, out, err = run(capsys, "--root", str(root), *argv)
        with capsys.disabled():  # a plain print would be read back as the next command's stdout
            print(err)
        assert code == 1 and "stale" in err and out == ""


def test_unknown_robot_and_unset_profile_are_refused(root, capsys):
    assert run(capsys, "--root", str(root), "index", "tank_07")[0] == 1
    code, _out, err = run(capsys, "--root", str(root), "facts", "rover_a", environ={})
    assert code == 1 and "HIVE_FLEET" in err


@pytest.mark.parametrize("argv", [[], ["index"], ["facts"], ["ask", "rover_a"], ["frobnicate"],
                                  ["facts", "rover_a", "--grep", "("], ["ask", "rover_a", "q", "-k", "0"],
                                  ["index", "rover_a", "--all"]])
def test_usage_errors_exit_2(root, capsys, argv):
    assert run(capsys, "--root", str(root), *argv)[0] == 2


# ---------------------------------------------------------------- index / facts / ask


def test_index_all_writes_every_robot_and_prints_the_gap(root, capsys):
    code, out, err = run(capsys, "--root", str(root), "index", "--all")
    print(out)
    assert code == 0
    assert "gap cam_b: no repo listed for this robot in fleet.laptop.yaml: empty index" in out
    assert read_json(root / "knowledge" / "index" / "cam_b.json")["facts"] == []
    assert read_json(root / "knowledge" / "index" / "rover_a.json")["facts"]


def test_facts_table_and_grep(root, capsys):
    assert run(capsys, "--root", str(root), "index", "rover_a", "--profile", "desktop")[0] == 0
    code, out, _err = run(capsys, "--root", str(root), "facts", "rover_a")
    lines = out.splitlines()
    with capsys.disabled():  # a plain print would be read back as the next command's stdout
        print(out)
    assert code == 0
    assert lines[0].split() == ["KEY", "VALUE", "CLASS", "SOURCE", "METHOD"]
    row = next(line for line in lines if line.startswith("serial.bridge.baud "))
    assert row.split() == ["serial.bridge.baud", "57600", "declared", CITE, "ast"]
    fmt = next(line for line in lines if line.startswith("serial.bridge.write_format "))
    assert "{left}\\n" in fmt  # the newline is shown escaped, the row stays one line
    code, out, _err = run(capsys, "--root", str(root), "facts", "rover_a", "--grep", r"^ino\.")
    rows = out.splitlines()[1:-1]
    assert code == 0 and rows and all(r.startswith("ino.fw.") for r in rows)


def test_ask_prints_cited_chunks_then_facts(root, capsys):
    assert run(capsys, "--root", str(root), "index", "rover_a")[0] == 0
    code, out, _err = run(capsys, "--root", str(root), "ask", "rover_a", "what baud does the serial port use?",
                          "-k", "2")
    print(out)
    assert code == 0
    chunk_part, fact_part = out.split("\nfacts", 1)
    assert "rover-code:src/bridge_pkg/bridge_pkg/bridge.py:" in chunk_part and "score" in chunk_part
    assert "serial.bridge.baud = 57600" in fact_part and CITE in fact_part


# ---------------------------------------------------------------- wrapper and console script


def test_wrapper_is_an_executable_bash_script_that_works_from_any_directory(root, tmp_path):
    assert WRAPPER.read_text().startswith("#!/usr/bin/env bash\n")
    assert os.access(WRAPPER, os.X_OK)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"),
           "HIVE_FLEET": "laptop"}
    usage = subprocess.run([str(WRAPPER)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert usage.returncode == 2
    built = subprocess.run([str(WRAPPER), "--root", str(root), "index", "rover_a"], cwd=tmp_path, env=env,
                           capture_output=True, text=True, timeout=120)
    assert built.returncode == 0, built.stderr
    facts = subprocess.run([str(WRAPPER), "--root", str(root), "facts", "rover_a", "--grep", "baud"], cwd=tmp_path,
                           env=env, capture_output=True, text=True, timeout=120)
    assert facts.returncode == 0, facts.stderr
    assert "serial.bridge.baud" in facts.stdout


def test_console_script_is_declared_in_setup_py():
    assert "'hive-agent = hive_agent.knowledge.cli:main'" in (REPO / "hive_agent" / "setup.py").read_text()
