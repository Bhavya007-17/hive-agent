#!/usr/bin/env python3
"""The Hive a self-check starts (A9): the pinned checkout and the v2-patched bridge core, or a refusal.

    hive_pin_check.py [--no-core]

The checkout is the one scripts/pins.sh resolves ($HIVE, else $HIVE_WS/src/hive): its HEAD must be the pinned
HIVE_COMMIT ($HIVE_COMMIT, else pins.sh's default) and its tracked files unchanged, because the self-checks run the
Executive and the bridge from that working tree (untracked files are not run, so they do not count). The core is
$HIVE_CORE_DIR (else ~/.hive-bridge/core, where the bridge loads it from): its package.json hive stamp must name a
patch of the checkout's bridge/patches at or past corebrum-core-rosbridge-actions.v2.patch (the rule of Hive's
coreStampProblem, scripts/backend-command.mjs, which the launcher's --agents applies) and the pinned SYNAPSE_COMMIT.
--no-core checks the checkout only, for a self-check that starts no bridge. Exit 0 OK, 1 a problem."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import contract_diff as cd

CORE_V2_PATCH = "corebrum-core-rosbridge-actions.v2.patch"  # Hive scripts/backend-command.mjs CORE_V2_PATCH


def _git(repo, *args):
    """git's stdout, or None when it fails."""
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _short(sha):
    return sha[:7] if isinstance(sha, str) else repr(sha)


def checkout_problems(repo, commit):
    """Why the checkout at repo is not the clean pinned commit (empty: it is)."""
    head = _git(repo, "rev-parse", "--verify", "HEAD")
    if head is None:
        return [f"{repo} is not a git checkout"]
    want = _git(repo, "rev-parse", "--verify", f"{commit}^{{commit}}")
    if want is None:
        return [f"the pin {_short(commit)} is not a commit in {repo} (scripts/bootstrap_ws.sh fetches it)"]
    if head != want:
        return [f"{repo} is at {_short(head)}, not the pinned {_short(want)} (scripts/bootstrap_ws.sh checks it out)"]
    changed = _git(repo, "status", "--porcelain", "--untracked-files=no")
    if changed is None:
        return [f"git status failed in {repo}"]
    if changed:
        paths = sorted(line.split(None, 1)[-1] for line in changed.splitlines())  # "XY path", stripped by _git
        return [f"{repo} has tracked changes, so it is not the pinned tree: {', '.join(paths)}"]
    return []


def core_dir():
    return Path(os.environ.get("HIVE_CORE_DIR") or Path.home() / ".hive-bridge" / "core")


def core_stamp(directory):
    """(the package.json text or None, its hive stamp dict or None)."""
    try:
        text = (Path(directory) / "package.json").read_text(encoding="utf-8")
    except OSError:
        return None, None
    try:
        hive = json.loads(text).get("hive")
    except (ValueError, AttributeError):
        return text, None
    return text, hive if isinstance(hive, dict) else None


def core_problems(directory, repo, synapse_commit):
    """Why the core at directory is not the v2-patched build of the pinned Synapse (empty: it is)."""
    text, hive = core_stamp(directory)
    patch = hive.get("patch") if hive else None
    try:
        patches = sorted(p.name for p in (Path(repo) / "bridge" / "patches").iterdir())
    except OSError:
        patches = []
    if not (isinstance(patch, str) and patch in patches and patch >= CORE_V2_PATCH):
        found = ("has no readable package.json" if text is None
                 else f"is stamped {json.dumps(patch)}" if isinstance(patch, str) else "has no Hive patch stamp")
        return [f"the bridge core at {directory} {found}; an agent fleet needs {CORE_V2_PATCH} or later, one of "
                f"{repo}/bridge/patches (build it there: HIVE_CORE_PATCH=1 bash bridge/scripts/build-core.sh)"]
    built = hive.get("synapse_commit")
    if built != synapse_commit:
        return [f"the bridge core at {directory} was built from synapse {_short(built)}, pinned "
                f"{_short(synapse_commit)}"]
    return []


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hive_pin_check", description=__doc__.split("\n")[0])
    parser.add_argument("--no-core", action="store_true", help="check the checkout only (no bridge is started)")
    args = parser.parse_args(argv)
    repo = cd.hive_checkout()
    try:
        commit = cd.pin("HIVE_COMMIT")
        synapse = None if args.no_core else cd.pin("SYNAPSE_COMMIT")
    except cd.SourceError as exc:
        print(f"hive_pin_check: FAIL: {exc}")
        return 1
    problems = checkout_problems(repo, commit)
    print(f"hive_pin_check: hive {repo} at {_short(_git(repo, 'rev-parse', 'HEAD'))} (pinned {_short(commit)})")
    if args.no_core:
        print("hive_pin_check: core not checked (--no-core: this self-check starts no bridge)")
    else:
        directory = core_dir()
        _, hive = core_stamp(directory)
        hive = hive or {}
        print(f"hive_pin_check: core {directory} patch {hive.get('patch')} synapse {_short(hive.get('synapse_commit'))}"
              f" (pinned {_short(synapse)})")
        problems += core_problems(directory, repo, synapse)
    if problems:
        for problem in problems:
            print(f"hive_pin_check: {problem}")
        print("hive_pin_check: FAIL")
        return 1
    print("hive_pin_check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
