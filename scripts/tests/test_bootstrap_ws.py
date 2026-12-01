"""scripts/bootstrap_ws.sh in a `git clone --recursive` of hive-system (A12.1).

There each submodule's `.git` is a file (`gitdir: ../../.git/modules/<path>`), not a directory, and the checkout is
still a checkout of its own. Bad cases first: a plain directory inside the superproject (no `.git` of its own, so a
bare `git -C <dir> rev-parse HEAD` answers with the superproject's HEAD), a pin mismatch read through a gitfile, a
gitfile whose git dir is gone. Then a recursive clone passes --verify-only, the clone mode never clones over a
submodule, and in-place clones (`.git` directories, the laptop's ~/hive_ws) still pass. Local tmp repos only: no
network, and the fixture agent has no scripts/index_check.py, so the index check is not reached."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BOOTSTRAP = REPO / "scripts" / "bootstrap_ws.sh"
BRANCH = "feature/agent-integration"
# Submodule path -> upstream name. bootstrap_ws.sh checks these three.
LAYOUT = {"src/hive": "hive", "ext/synapse": "synapse", "src/agent": "agent"}


def clean_env(**extra):
    """No GIT_* from the caller (GIT_DIR etc. would redirect git), no global or system git config."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1", **extra)
    return env


def git(*args, cwd=None):
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "protocol.file.allow=always",
           "-c", "init.defaultBranch=main", *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True, env=clean_env(),
                          timeout=60).stdout.strip()


def commit(repo, name, text):
    (repo / name).write_text(text, encoding="utf-8")
    git("-C", str(repo), "add", "-A")
    git("-C", str(repo), "commit", "-q", "-m", name)
    return git("-C", str(repo), "rev-parse", "HEAD")


@pytest.fixture(scope="module")
def origin(tmp_path_factory):
    """Upstreams hive (two commits, pinned at the second), synapse and agent, and a superproject with them as
    submodules at LAYOUT's paths. Returns (superproject, {name: (upstream, pinned commit)}, hive's older commit)."""
    root = tmp_path_factory.mktemp("origin")
    ups = {}
    for name in LAYOUT.values():
        up = root / name
        git("init", "-q", str(up))
        ups[name] = up
    hive_old = commit(ups["hive"], "README", "old\n")
    pins = {name: (up, commit(up, "PINNED", f"{name} pinned\n")) for name, up in ups.items()}
    sup = root / "hive-system"
    git("init", "-q", str(sup))
    for path, name in LAYOUT.items():
        git("-C", str(sup), "submodule", "add", "-q", str(ups[name]), path)
    git("-C", str(sup), "commit", "-q", "-m", "submodules")
    return sup, pins, hive_old


@pytest.fixture
def recursive(origin, tmp_path):
    """A fresh `git clone --recursive` of the superproject: every checked path's .git is a file."""
    sup, pins, _ = origin
    ws = tmp_path / "ws"
    git("clone", "-q", "--recursive", str(sup), str(ws))
    for path in LAYOUT:
        assert (ws / path / ".git").is_file(), f"{path}/.git should be a gitfile in a recursive clone"
    return ws


def bootstrap(ws, pins, *args, hive_commit=None):
    nowhere = ws.parent / "no-such-remote"  # a clone attempt fails loudly instead of reaching the network
    env = clean_env(HIVE_WS=str(ws), HIVE_BRANCH=BRANCH, HIVE_COMMIT=hive_commit or pins["hive"][1],
                    SYNAPSE_COMMIT=pins["synapse"][1], HIVE_REPO=str(nowhere), SYNAPSE_REPO=str(nowhere))
    done = subprocess.run(["bash", str(BOOTSTRAP), *args], capture_output=True, text=True, env=env, timeout=120)
    return done.returncode, done.stdout, done.stderr


def test_a_plain_directory_in_the_superproject_is_not_a_checkout(origin, recursive):
    _, pins, _ = origin
    ws = recursive
    for path in LAYOUT:
        (ws / path / ".git").unlink()
    # The trap a looser check falls into: git still answers from the superproject.
    assert git("-C", str(ws / "src" / "hive"), "rev-parse", "--show-toplevel") == str(ws)
    rc, out, err = bootstrap(ws, pins, "--verify-only")
    assert rc == 1, out + err
    assert f"FAIL  hive ({BRANCH}): {ws}/src/hive is not a git checkout" in out
    assert f"FAIL  synapse: {ws}/ext/synapse is not a git checkout" in out
    assert f"FAIL  agent repo missing at {ws}/src/agent" in out
    assert out.rstrip().endswith("BOOTSTRAP: FAIL")


def test_a_pin_mismatch_read_through_a_gitfile_is_refused(origin, recursive):
    _, pins, hive_old = origin
    rc, out, err = bootstrap(recursive, pins, "--verify-only", hive_commit=hive_old)
    assert rc == 1, out + err
    assert f"FAIL  hive ({BRANCH}) at {pins['hive'][1]}, pinned to {hive_old}" in out
    assert out.rstrip().endswith("BOOTSTRAP: FAIL")


def test_a_gitfile_whose_git_dir_is_gone_does_not_pass(origin, recursive):
    _, pins, _ = origin
    ws = recursive
    shutil.move(str(ws / ".git" / "modules" / "src" / "hive"), str(ws / "moved-away"))
    rc, out, err = bootstrap(ws, pins, "--verify-only")
    assert rc != 0, out + err
    assert "BOOTSTRAP: OK" not in out


def test_a_recursive_clone_passes_verify_only(origin, recursive):
    _, pins, _ = origin
    ws = recursive
    rc, out, err = bootstrap(ws, pins, "--verify-only")
    assert "not a git checkout" not in out and "agent repo missing" not in out, out
    assert f"ok    hive ({BRANCH}) at {pins['hive'][1]}" in out
    assert f"ok    synapse at {pins['synapse'][1]}" in out
    assert f"ok    agent repo at {ws}/src/agent" in out
    assert rc == 0 and out.rstrip().endswith("BOOTSTRAP: OK"), out + err


def test_the_clone_mode_never_clones_over_a_submodule(origin, recursive):
    _, pins, _ = origin
    ws = recursive
    rc, out, err = bootstrap(ws, pins)
    assert rc == 0 and out.rstrip().endswith("BOOTSTRAP: OK"), out + err
    for path, name in LAYOUT.items():
        assert (ws / path / ".git").is_file()
        assert git("-C", str(ws / path), "rev-parse", "HEAD") == pins[name][1]


def test_in_place_clones_still_pass(origin, tmp_path):
    """The laptop's ~/hive_ws: each checkout has a .git directory."""
    _, pins, _ = origin
    ws = tmp_path / "ws"
    for path, name in LAYOUT.items():
        git("clone", "-q", str(pins[name][0]), str(ws / path))
        assert (ws / path / ".git").is_dir()
    rc, out, err = bootstrap(ws, pins, "--verify-only")
    assert rc == 0 and out.rstrip().endswith("BOOTSTRAP: OK"), out + err
