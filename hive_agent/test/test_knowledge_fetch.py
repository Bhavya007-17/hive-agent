"""knowledge/fetch.py: clone each robot's repos at the fleet pin into knowledge/cache/<robot_id>/<name>/.

Falsification first, on local file:// repos in tmp_path: an existing clone at another commit is REFUSED (and left
untouched) unless --refresh; a pin the repo does not have FAILS and leaves nothing behind; a checkout whose HEAD is
not the pin after checkout FAILS; only git is ever run, and only clone / checkout / rev-parse. Then: the clone is
detached at the pin and read-only, a second run keeps it ("ok"), --refresh replaces it, a robot with no repo prints
a gap line.
"""
import importlib.util
import os
import stat
import subprocess
from pathlib import Path

import pytest

from test_knowledge_fixtures import commit_files, git, make_git_repo, repo_entry, write_fleet

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("knowledge_fetch", REPO / "knowledge" / "fetch.py")
fetch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch)


@pytest.fixture
def upstream(tmp_path):
    path = tmp_path / "upstream" / "code"
    c1 = make_git_repo(path, {"src/a.py": "A = 1\n", "README.md": "one\n"})
    c2 = commit_files(path, {"README.md": "two\n"})
    return path, c1, c2


def head(path):
    return git("-C", str(path), "rev-parse", "HEAD")


def writable_paths(path):
    found = []
    for base, dirs, files in os.walk(path):
        for name in [base] + [os.path.join(base, f) for f in files]:
            if os.lstat(name).st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                found.append(name)
    return found


def cleanup(path):
    """pytest's tmp_path cleanup needs write bits back."""
    if Path(path).exists():
        fetch.make_writable(path)


# ---------------------------------------------------------------- refusals (first)


def test_existing_clone_at_another_commit_is_refused_without_refresh(tmp_path, upstream):
    source, c1, c2 = upstream
    dest = tmp_path / "cache" / "rover_a" / "code"
    assert fetch.fetch_repo(f"file://{source}", c1, dest)[0] == "cloned"
    status, message = fetch.fetch_repo(f"file://{source}", c2, dest)
    print(message)
    assert status == "refused" and c1 in message and c2 in message and "--refresh" in message
    assert head(dest) == c1
    cleanup(dest)


def test_unknown_pin_fails_and_leaves_nothing(tmp_path, upstream):
    source, _c1, _c2 = upstream
    dest = tmp_path / "cache" / "rover_a" / "code"
    status, message = fetch.fetch_repo(f"file://{source}", "f" * 40, dest)
    print(message)
    assert status == "failed"
    assert not dest.exists() and list(dest.parent.iterdir()) == []


def test_head_not_the_pin_after_checkout_fails(tmp_path, upstream, monkeypatch):
    source, c1, _c2 = upstream
    dest = tmp_path / "cache" / "rover_a" / "code"
    monkeypatch.setattr(fetch, "rev_parse_head", lambda path: "0" * 40)
    status, message = fetch.fetch_repo(f"file://{source}", c1, dest)
    print(message)
    assert status == "failed" and "0" * 40 in message and c1 in message
    assert not dest.exists() and list(dest.parent.iterdir()) == []


def test_existing_directory_that_is_not_a_checkout_is_refused(tmp_path, upstream):
    source, c1, _c2 = upstream
    dest = tmp_path / "cache" / "rover_a" / "code"
    dest.mkdir(parents=True)
    (dest / "keep.txt").write_text("mine")
    status, message = fetch.fetch_repo(f"file://{source}", c1, dest)
    assert status == "refused" and "--refresh" in message
    assert (dest / "keep.txt").read_text() == "mine"


def test_only_git_clone_checkout_and_rev_parse_are_run(tmp_path, upstream, monkeypatch):
    source, c1, _c2 = upstream
    calls, real_run = [], subprocess.run

    def spy(argv, *args, **kwargs):
        calls.append(list(argv))
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr(fetch.subprocess, "run", spy)
    dest = tmp_path / "cache" / "rover_a" / "code"
    assert fetch.fetch_repo(f"file://{source}", c1, dest)[0] == "cloned"
    assert fetch.fetch_repo(f"file://{source}", c1, dest)[0] == "ok"
    assert calls and all(argv[0] == "git" for argv in calls)
    subcommands = {next(a for a in argv[1:] if a in fetch.GIT_SUBCOMMANDS) for argv in calls}
    assert subcommands <= {"clone", "checkout", "rev-parse"}
    with pytest.raises(fetch.FetchError, match="not allowed"):
        fetch.git(["status"])
    cleanup(dest)


# ---------------------------------------------------------------- clone, keep, refresh


def test_clone_is_detached_at_the_pin_and_read_only_and_kept_on_a_second_run(tmp_path, upstream):
    source, c1, _c2 = upstream
    dest = tmp_path / "cache" / "rover_a" / "code"
    status, message = fetch.fetch_repo(f"file://{source}", c1, dest)
    assert status == "cloned", message
    assert head(dest) == c1
    assert git("-C", str(dest), "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"  # detached
    assert (dest / "README.md").read_text() == "one\n"
    assert writable_paths(dest) == []
    inode = dest.stat().st_ino
    status, message = fetch.fetch_repo(f"file://{source}", c1, dest)
    assert status == "ok" and dest.stat().st_ino == inode and writable_paths(dest) == []
    cleanup(dest)


def test_refresh_replaces_a_clone_at_another_commit(tmp_path, upstream):
    source, c1, c2 = upstream
    dest = tmp_path / "cache" / "rover_a" / "code"
    assert fetch.fetch_repo(f"file://{source}", c1, dest)[0] == "cloned"
    status, message = fetch.fetch_repo(f"file://{source}", c2, dest, refresh=True)
    assert status == "refreshed", message
    assert head(dest) == c2 and (dest / "README.md").read_text() == "two\n" and writable_paths(dest) == []
    cleanup(dest)


# ---------------------------------------------------------------- main (fleet driven)


@pytest.fixture
def fleet_root(tmp_path, upstream, monkeypatch):
    source, c1, c2 = upstream
    root = tmp_path / "root"
    root.mkdir()
    url = "https://example.invalid/fixture/code"
    write_fleet(root, [("rover_a", [repo_entry("code", c1, url=url)]), ("cam_b", [])])
    monkeypatch.setattr(fetch, "clone_source", lambda u: f"file://{source}" if u == url else u)
    yield root, c1, c2
    cleanup(root / "knowledge" / "cache")


def test_main_refuses_an_invalid_fleet(fleet_root, capsys):
    root, _c1, _c2 = fleet_root
    path = root / "fleet.laptop.yaml"
    path.write_text(path.read_text().replace("https://example.invalid", "http://example.invalid"))
    assert fetch.main(["--root", str(root), "--profile", "laptop"], environ={}) == 1
    assert "url must be" in capsys.readouterr().err


def test_main_refuses_an_unknown_robot_and_bad_usage(fleet_root, capsys):
    root, _c1, _c2 = fleet_root
    assert fetch.main(["--root", str(root), "--profile", "laptop", "--robot", "tank_07"], environ={}) == 1
    assert fetch.main(["--root", str(root), "--profile", "prod"], environ={}) == 2
    assert fetch.main(["--root", str(root)], environ={}) == 1  # no profile: never guessed


def test_main_clones_keeps_and_prints_gaps(fleet_root, capsys):
    root, c1, _c2 = fleet_root
    assert fetch.main(["--root", str(root), "--profile", "laptop"], environ={}) == 0
    out = capsys.readouterr().out
    assert f"cloned rover_a/code @ {c1}" in out
    assert "gap cam_b: no repo listed for this robot in fleet.laptop.yaml" in out
    assert out.splitlines()[-1] == "FETCH: OK (1 repos, 1 gaps)"
    assert head(root / "knowledge" / "cache" / "rover_a" / "code") == c1
    assert fetch.main(["--root", str(root), "--robot", "rover_a"], environ={"HIVE_FLEET": "desktop"}) == 0
    out = capsys.readouterr().out
    assert f"ok rover_a/code @ {c1}" in out and not [line for line in out.splitlines() if line.startswith("gap ")]


def test_main_refusal_exits_1_and_refresh_recovers(fleet_root, capsys):
    root, c1, c2 = fleet_root
    assert fetch.main(["--root", str(root), "--profile", "laptop"], environ={}) == 0
    for profile in ("laptop", "desktop"):
        path = root / f"fleet.{profile}.yaml"
        path.write_text(path.read_text().replace(c1, c2))
    assert fetch.main(["--root", str(root), "--profile", "laptop"], environ={}) == 1
    out = capsys.readouterr().out
    assert "REFUSED rover_a/code" in out and out.splitlines()[-1] == "FETCH: FAIL (1 problems)"
    assert fetch.main(["--root", str(root), "--profile", "laptop", "--refresh"], environ={}) == 0
    assert head(root / "knowledge" / "cache" / "rover_a" / "code") == c2
