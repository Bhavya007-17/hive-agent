"""The instance's command line: where its repo root comes from, and the usage refusals (no ROS needed).

The phase names the command `ros2 run hive_agent instance --robot <id>`: run from the agent repo, it must find
robots/<id>.yaml there without --root or HIVE_AGENT_ROOT.
"""
from pathlib import Path

from hive_agent.core.instance import main, resolve_root

REPO = Path(__file__).resolve().parents[2]


def make_repo(tmp_path, robot="robot_t"):
    (tmp_path / "robots").mkdir()
    (tmp_path / "robots" / f"{robot}.yaml").write_text("schema: hive.body.v1\n", encoding="utf-8")
    return tmp_path


def test_root_argument_wins(tmp_path):
    assert resolve_root("/a/repo", {"HIVE_AGENT_ROOT": "/b"}, make_repo(tmp_path), "robot_t") == Path("/a/repo")


def test_environment_root_comes_next(tmp_path):
    assert resolve_root(None, {"HIVE_AGENT_ROOT": "/b"}, make_repo(tmp_path), "robot_t") == Path("/b")


def test_working_directory_holding_the_body_file(tmp_path):
    repo = make_repo(tmp_path)
    assert resolve_root(None, {}, repo, "robot_t") == repo


def test_working_directory_without_the_body_file_is_no_root(tmp_path):
    make_repo(tmp_path, robot="other")
    assert resolve_root(None, {}, tmp_path, "robot_t") is None
    assert resolve_root(None, {"HIVE_AGENT_ROOT": ""}, tmp_path, "robot_t") is None


def test_main_without_a_root_is_a_usage_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["--robot", "robot_t"], environ={"ROS_DOMAIN_ID": "77"}) == 2
    assert "robots/robot_t.yaml" in capsys.readouterr().err


def test_main_from_the_repo_finds_its_root(monkeypatch, capsys):
    # run from the repo with no --root: it gets past the root and stops at the missing Hive domain
    monkeypatch.chdir(REPO)
    assert main(["--robot", "lidar_01"], environ={}) == 2
    assert "ROS_DOMAIN_ID must be set" in capsys.readouterr().err
