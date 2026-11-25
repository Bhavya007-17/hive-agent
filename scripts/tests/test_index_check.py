"""scripts/index_check.py: bootstrap refuses a missing or stale knowledge index (Phase A9: no stale index passes).

Each refusal is shown before a fresh index passes. The fixture is a tmp root with fleet.<profile>.yaml and
knowledge/index/<id>.json in the hive.knowledge-index.v1 format; freshness is hive_agent.knowledge.index's own rule
(the indexed repos, commits and paths equal the fleet file's pins).
"""
import json

import yaml

import index_check

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def doc(robot_id, repos):
    return {"schema": "hive.knowledge-index.v1", "robot_id": robot_id, "built_at": "2026-11-25T00:00:00Z",
            "repos": repos, "facts": [], "chunks": [], "gaps": []}


def repo(commit):
    return {"name": "car-ws", "url": "https://example.invalid/car-ws", "commit": commit, "role": "car"}


def make_root(tmp_path, fleet_repos, index_repos, profiles=("laptop",), write_index=True):
    for profile in profiles:
        (tmp_path / f"fleet.{profile}.yaml").write_text(yaml.safe_dump(
            {"schema": "hive.fleet.v1", "robots": [{"id": "car_a", "repos": fleet_repos}]}))
    if write_index:
        (tmp_path / "knowledge/index").mkdir(parents=True)
        (tmp_path / "knowledge/index/car_a.json").write_text(json.dumps(doc("car_a", index_repos)))
    return tmp_path


def test_missing_index_fails(tmp_path, capsys):
    root = make_root(tmp_path, [], [], write_index=False)
    assert index_check.main(["--root", str(root), "--profile", "laptop"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  index car_a (laptop): no index for car_a" in out


def test_stale_commit_fails(tmp_path, capsys):
    root = make_root(tmp_path, [repo(COMMIT_B)], [repo(COMMIT_A)])
    assert index_check.main(["--root", str(root), "--profile", "laptop"]) == 1
    out = capsys.readouterr().out
    assert f"repo car-ws indexed at {COMMIT_A}, fleet.laptop.yaml pins {COMMIT_B}" in out
    assert "INDEX: FAIL" in out


def test_fresh_index_passes(tmp_path, capsys):
    root = make_root(tmp_path, [repo(COMMIT_A)], [repo(COMMIT_A)])
    assert index_check.main(["--root", str(root), "--profile", "laptop"]) == 0
    out = capsys.readouterr().out
    assert "ok    index car_a (laptop) fresh: car-ws@aaaaaaaaaaaa" in out
    assert "INDEX: OK" in out


def test_default_checks_every_profile_file(tmp_path, capsys):
    root = make_root(tmp_path, [repo(COMMIT_A)], [repo(COMMIT_A)], profiles=("laptop", "desktop"))
    (root / "fleet.desktop.yaml").write_text(yaml.safe_dump(
        {"schema": "hive.fleet.v1", "robots": [{"id": "car_a", "repos": [repo(COMMIT_B)]}]}))
    assert index_check.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "ok    index car_a (laptop) fresh" in out
    assert "FAIL  index car_a (desktop)" in out


def test_no_fleet_file_is_a_failure_not_a_pass(tmp_path, capsys):
    assert index_check.main(["--root", str(tmp_path)]) == 1
    assert "no fleet.<profile>.yaml" in capsys.readouterr().out
