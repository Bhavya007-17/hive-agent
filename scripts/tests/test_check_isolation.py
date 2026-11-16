"""Tests for scripts/check_isolation.sh: the agent code cannot reach the emulator.

Falsification first: every rule is shown FAILING on a scratch repository with one planted
violation before the same layout without violations is shown PASSING. The scratch repositories
are miniatures of the repo layout built in tmp_path with `git init` (planted files stay untracked
unless a test commits them), so a verdict never depends on work in progress in the real repo.
The real repo is judged by running the script on it, not by these tests.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "check_isolation.sh"
CAR_ID_RE = re.compile(r"camera_01|lidar_01|gripper_01")

# Everything in here is allowed: car ids only in tests, docs and data; control-channel names only
# outside hive_agent/ and hive_car_stack/.
CLEAN_TREE = {
    ".gitignore": "__pycache__/\n*.pyc\nruns/*\n",
    "hive_agent/hive_agent/__init__.py": '"""HIVE instance agent core."""\n',
    "hive_agent/test/test_hive_agent_import.py": "import hive_agent\n",
    "hive_car_stack/hive_car_stack/__init__.py": '"""Per-car nodes on the agent machine."""\n',
    "hive_car_stack/launch/.gitkeep": "",
    "hive_car_emulator/hive_car_emulator/__init__.py": '"""Emulated cars (laptop only)."""\n',
    "hive_car_emulator/hive_car_emulator/world.py": "def main(argv=None):\n    return 0\n",
    "hive_car_emulator/test/test_world.py": 'CAR = "lidar_01"\n',
    "scripts/tool.py": '"""A gate script."""\nimport json\n',
    "scripts/tool.sh": "#!/usr/bin/env bash\necho ok\n",
    "scripts/tests/test_tool.py": 'CARS = ["camera_01", "lidar_01", "gripper_01"]\n',
    "docs/EMULATED_INTERFACE.md": "camera_01 lidar_01 gripper_01; tests use /emu/request through emu_ctl\n",
    "robots/gripper_01.yaml": "robot_id: gripper_01\n",
}


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60, check=True
    ).stdout


def make_repo(tmp_path, extra=None):
    """A scratch git work tree holding CLEAN_TREE plus `extra` ({path: text appended})."""
    root = tmp_path / "repo"
    files = dict(CLEAN_TREE)
    for path, text in (extra or {}).items():
        files[path] = files.get(path, "") + text
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    git(root, "init", "-q")
    return root


def run_gate(*args):
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, timeout=60)


def rule_lines(stdout, rule):
    return [line for line in stdout.splitlines() if line.startswith(f"[isolation] rule {rule}:")]


# ---------------------------------------------------------------- rejections (planted violations)

VIOLATIONS = [
    pytest.param(1, "hive_agent/hive_agent/sneak.py", "import hive_car_emulator.world\n", id="rule1_core_imports_emulator"),
    pytest.param(
        1, "hive_agent/test/test_sneak.py", "from hive_car_emulator import world\n", id="rule1_agent_test_imports_emulator"
    ),
    pytest.param(2, "hive_agent/hive_agent/cars.py", 'CAR = "gripper_01"\n', id="rule2_car_id_in_core"),
    pytest.param(3, "hive_agent/hive_agent/truth.py", 'TOPIC = "/emu/truth"\n', id="rule3_core_names_truth_topic"),
    pytest.param(
        3, "hive_car_stack/hive_car_stack/ctl.py", "from x.control_client import EmulatorControl\n", id="rule3_stack_client"
    ),
    pytest.param(3, "hive_car_stack/launch/cars.launch.py", "CMD = ['emu_ctl.py', 'reset']\n", id="rule3_launch_emu_ctl"),
    pytest.param(3, "hive_agent/hive_agent/node.py", 'NODE = "emulator_control"\n', id="rule3_core_control_node"),
    pytest.param(4, "scripts/tool.py", 'ROBOT = "lidar_01"\n', id="rule4_script_py"),
    pytest.param(4, "scripts/tool.sh", "ROBOT=camera_01\n", id="rule4_script_sh"),
    pytest.param(4, "hive_car_emulator/hive_car_emulator/world.py", 'LIDAR = "lidar_01"\n', id="rule4_emulator_package"),
    pytest.param(4, "scripts/tool.py", 'ROBOT = "lidar_01"  # isolation-ok:\n', id="rule4_marker_without_reason"),
    pytest.param(4, "scripts/new_tool.py", 'ROBOT = "gripper_01"  # isolation-ok:   \n', id="rule4_marker_blank_reason"),
]


@pytest.mark.parametrize("rule, path, text", VIOLATIONS)
def test_planted_violation_fails_its_rule(tmp_path, rule, path, text):
    root = make_repo(tmp_path, {path: text})
    assert f"?? {path}" in git(root, "status", "--porcelain", "--untracked-files=all")  # judged while untracked
    result = run_gate("--root", str(root))
    assert result.returncode == 1, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == "ISOLATION: FAIL"
    assert any("FAIL" in line for line in rule_lines(result.stdout, rule)), result.stdout
    assert any(line.startswith(f"{path}:") for line in lines), f"the violating line is not printed:\n{result.stdout}"
    for other in {1, 2, 3, 4} - {rule}:
        assert any("ok" in line for line in rule_lines(result.stdout, other)), result.stdout


def test_committed_violation_fails_too(tmp_path):
    root = make_repo(tmp_path, {"hive_agent/hive_agent/cars.py": 'CAR = "camera_01"\n'})
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "plant")
    assert git(root, "status", "--porcelain") == ""  # tracked and committed
    result = run_gate("--root", str(root))
    assert result.returncode == 1
    assert any("FAIL" in line for line in rule_lines(result.stdout, 2))


def test_git_grep_error_is_a_fail_not_empty(tmp_path):
    """git grep dies on an invalid grep.patternType (exit 128) while rev-parse still works."""
    root = make_repo(tmp_path)
    git(root, "config", "grep.patternType", "bogus")
    result = run_gate("--root", str(root))
    assert result.returncode == 1, result.stdout
    assert result.stdout.splitlines()[-1] == "ISOLATION: FAIL"
    for rule in (1, 2, 3, 4):
        assert any("git grep error" in line for line in rule_lines(result.stdout, rule)), result.stdout


def test_root_that_is_not_a_git_work_tree_fails(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    result = run_gate("--root", str(plain))
    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == "ISOLATION: FAIL"


def test_root_below_the_top_of_a_work_tree_fails(tmp_path):
    """Pathspecs are relative to --root: a subdirectory would make every grep 'empty'."""
    root = make_repo(tmp_path, {"hive_agent/hive_agent/cars.py": 'CAR = "camera_01"\n'})
    result = run_gate("--root", str(root / "hive_agent"))
    assert result.returncode == 1
    assert "top of a git work tree" in result.stdout
    assert result.stdout.splitlines()[-1] == "ISOLATION: FAIL"


@pytest.mark.parametrize("args", [["--root"], ["--frobnicate"], ["--root", "/nonexistent/hive/root"]])
def test_usage_errors_exit_2(args):
    result = run_gate(*args)
    assert result.returncode == 2
    assert "usage" in result.stderr or "not a directory" in result.stderr


# ---------------------------------------------------------------- acceptance (after the rejections)

ALLOWED = [
    pytest.param("scripts/tests/test_more.py", 'CAR = "camera_01"\n', id="car_id_in_scripts_tests"),
    pytest.param("hive_car_emulator/test/test_more.py", 'CAR = "gripper_01"\n', id="car_id_in_emulator_tests"),
    pytest.param("hive_agent/test/test_more.py", 'CAR = "camera_01"\n', id="car_id_in_agent_tests_rule2_is_core_only"),
    pytest.param("docs/more.md", "lidar_01 publishes /scan; the emulator_control node\n", id="docs"),
    pytest.param("robots/camera_01.yaml", "robot_id: camera_01\n", id="data_file"),
    pytest.param(
        "hive_agent/hive_agent/__pycache__/x.py", 'CAR = "lidar_01"\nimport hive_car_emulator\n', id="ignored_not_judged"
    ),
]


def test_clean_scratch_repo_passes(tmp_path):
    root = make_repo(tmp_path)
    result = run_gate("--root", str(root))
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    assert lines[-1] == "ISOLATION: PASS"
    commands = [line for line in lines if line.startswith("$ git ")]
    assert len(commands) == 4 and all("grep --untracked" in c for c in commands)
    for rule in (1, 2, 3, 4):
        assert any("ok" in line for line in rule_lines(result.stdout, rule))


@pytest.mark.parametrize("path, text", ALLOWED)
def test_allowed_mentions_pass(tmp_path, path, text):
    root = make_repo(tmp_path, {path: text})
    result = run_gate("--root", str(root))
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == "ISOLATION: PASS"


def test_marker_with_reason_is_a_note_not_a_violation(tmp_path):
    line = 'EXAMPLE = "lidar_01"  # isolation-ok: usage example printed by --help\n'
    root = make_repo(tmp_path, {"scripts/tool.py": line})
    result = run_gate("--root", str(root))
    assert result.returncode == 0, result.stdout
    assert any(row.startswith("[isolation] note") and "scripts/tool.py" in row for row in result.stdout.splitlines())
    assert result.stdout.splitlines()[-1] == "ISOLATION: PASS"


def test_marker_does_not_excuse_other_lines_of_the_same_file(tmp_path):
    text = 'EXAMPLE = "lidar_01"  # isolation-ok: usage example\nROBOT = "camera_01"\n'
    root = make_repo(tmp_path, {"scripts/tool.py": text})
    result = run_gate("--root", str(root))
    assert result.returncode == 1
    assert any("FAIL" in line for line in rule_lines(result.stdout, 4))


def test_script_is_executable_bash_without_car_id_literal():
    text = SCRIPT.read_text()
    assert text.startswith("#!/usr/bin/env bash\n")
    assert os.access(SCRIPT, os.X_OK)
    assert not CAR_ID_RE.search(text)


@pytest.mark.parametrize("name", ["interface_manifest.py", "rosbridge_probe.py", "a0e_quirks.py"])
def test_tools_carry_no_car_id_literal(name):
    assert not CAR_ID_RE.search((REPO / "scripts" / name).read_text())
