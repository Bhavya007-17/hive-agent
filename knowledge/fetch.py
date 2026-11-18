#!/usr/bin/env python3
"""Clone each robot's code repos at the fleet pin into knowledge/cache/<robot_id>/<name>/ (Phase A3).

    python3 knowledge/fetch.py [--root DIR] [--profile laptop|desktop] [--robot ID]... [--refresh]

The repos come from fleet.<profile>.yaml `repos` (validated by scripts/fleet.py); the profile from --profile, else
HIVE_FLEET / .env (never guessed). Per repo:
    git clone --no-checkout <url> <partial dir>; git checkout --detach <commit>; git rev-parse HEAD == commit;
    move into place; chmod -R a-w.
An existing clone at the pin is kept ("ok", made read-only again). An existing directory at another commit, or one
that is not a checkout, is REFUSED unless --refresh (then made writable, removed and cloned again). A failed clone
leaves nothing behind. A robot with no repo prints a gap line. The car code is never built, run or imported: the
only program run is git, and only clone / checkout / rev-parse (hooks disabled, LFS smudge skipped).

Output: one line per repo (cloned / ok / refreshed / REFUSED / FAILED) and per gap, then
`FETCH: OK (<n> repos, <g> gaps)` or `FETCH: FAIL (<n> problems)`. Exit status: 0 ok, 1 refused / failed, 2 usage.
"""
import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(REPO_ROOT / "scripts")
if _SCRIPTS not in sys.path:  # scripts/fleet.py validates the fleet file and resolves the profile
    sys.path.insert(0, _SCRIPTS)
import fleet  # noqa: E402

GIT_SUBCOMMANDS = ("clone", "checkout", "rev-parse", "cat-file")
GIT_TIMEOUT_S = 600
# Global options for every git call: no hook ever runs (a template or global hooksPath could install one).
_GIT_OPTIONS = ["-c", "core.hooksPath=/dev/null", "-c", "advice.detachedHead=false"]
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


class FetchError(Exception):
    """A git call that is not allowed or did not succeed."""


def _git_env(ceiling=None):
    """The environment for git: no GIT_* variable from the caller (GIT_DIR etc. would redirect it), no prompts,
    no LFS downloads, and no repository discovery above `ceiling`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_LFS_SKIP_SMUDGE": "1"})
    if ceiling is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling)
    return env


def git(args, cwd=None, ceiling=None):
    """Run `git <args>`; only the subcommands in GIT_SUBCOMMANDS are allowed. Returns stdout. Raises FetchError."""
    sub = next((a for a in args if not a.startswith("-") and a not in _option_values(args)), None)
    if sub not in GIT_SUBCOMMANDS:
        raise FetchError(f"git subcommand {sub!r} is not allowed (only {', '.join(GIT_SUBCOMMANDS)})")
    try:
        result = subprocess.run(["git", *_GIT_OPTIONS, *args], cwd=cwd, env=_git_env(ceiling), capture_output=True,
                                text=True, timeout=GIT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        raise FetchError(f"git {sub}: {exc}") from exc
    if result.returncode != 0:
        detail = " ".join(result.stderr.split()) or f"exit status {result.returncode}"
        raise FetchError(f"git {sub}: {detail}")
    return result.stdout.strip()


def _option_values(args):
    """Arguments that are the value of a -C / -c option (not a subcommand)."""
    return {args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-C", "-c")}


def rev_parse_head(path):
    """HEAD of the checkout at `path` (its own .git only, never a repo above it), None when there is none."""
    path = Path(path)
    if not (path / ".git").exists():
        return None
    try:
        return git(["-C", str(path), "rev-parse", "HEAD"], ceiling=path.parent)
    except FetchError:
        return None


def _chmod_tree(path, change):
    for base, dirs, files in os.walk(path):
        for name in [base] + [os.path.join(base, f) for f in files]:
            mode = os.lstat(name).st_mode
            if not stat.S_ISLNK(mode):
                os.chmod(name, change(stat.S_IMODE(mode)))


def make_read_only(path):
    """chmod -R a-w (symlinks are left alone; their targets are inside the tree or not ours)."""
    _chmod_tree(path, lambda mode: mode & ~_WRITE_BITS)


def make_writable(path):
    """chmod -R u+w, so the tree can be removed."""
    _chmod_tree(path, lambda mode: mode | stat.S_IWUSR)


def _remove_tree(path):
    path = Path(path)
    if path.exists() or path.is_symlink():
        make_writable(path)
        shutil.rmtree(path)


def clone_source(url):
    """Where to clone `url` from: the URL itself (tests point it at a local file:// repo)."""
    return url


def _clone(url, commit, dest):
    """Clone into a partial directory beside dest, check out the pin, verify HEAD, move into place, make read-only.
    Returns None on success, else the problem; nothing is left behind on failure."""
    partial = dest.parent / f".{dest.name}.partial"
    _remove_tree(partial)
    try:
        git(["clone", "--quiet", "--no-checkout", clone_source(url), str(partial)])
        git(["-C", str(partial), "checkout", "--quiet", "--detach", commit], ceiling=partial.parent)
        head = rev_parse_head(partial)
        if head != commit:
            raise FetchError(f"HEAD after checkout is {head}, not the pin {commit}")
        os.replace(partial, dest)
    except (FetchError, OSError) as exc:
        _remove_tree(partial)
        return str(exc)
    make_read_only(dest)
    return None


def fetch_repo(url, commit, dest, refresh=False):
    """(status, message) for one repo: status ok | cloned | refreshed | refused | failed."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    replaced = False
    if dest.exists() or dest.is_symlink():
        head = rev_parse_head(dest)
        if head == commit:
            make_read_only(dest)
            return "ok", f"already at the pin ({dest})"
        found = f"HEAD {head}" if head else "not a git checkout"
        if not refresh:
            return "refused", (f"{dest} exists ({found}) but the fleet pins {commit}; nothing changed "
                               "(pass --refresh to remove it and clone again)")
        _remove_tree(dest)
        replaced = True
    problem = _clone(url, commit, dest)
    if problem:
        return "failed", f"{url} @ {commit}: {problem}"
    return ("refreshed" if replaced else "cloned"), f"{url} -> {dest}"


def _parser():
    parser = argparse.ArgumentParser(prog="fetch.py", description="Clone each robot's code repos at the fleet pin.")
    parser.add_argument("--root", default=str(REPO_ROOT), help="repo root holding fleet.*.yaml (default: this repo)")
    parser.add_argument("--profile", choices=fleet.PROFILES, help="fleet profile (default: HIVE_FLEET / .env)")
    parser.add_argument("--robot", action="append", default=[], metavar="ID", help="only this robot (repeatable)")
    parser.add_argument("--refresh", action="store_true",
                        help="re-clone a cache directory that is not at the pin (it is removed first)")
    return parser


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    root = Path(args.root)
    try:
        profile = args.profile or fleet.resolve_profile(environ, root / ".env")
        data = fleet.load_fleet(root / f"fleet.{profile}.yaml")
        invalid = fleet.validate_fleet(data, profile)
        if invalid:
            raise fleet.FleetError(f"fleet.{profile}.yaml does not validate ({len(invalid)} problems): "
                                   + "; ".join(invalid))
        robot_ids = args.robot or [robot["id"] for robot in data["robots"]]
        plan = [(rid, fleet.robot_repos(data, profile, rid)) for rid in robot_ids]
    except fleet.FleetError as exc:
        print(f"fetch.py: {exc}", file=sys.stderr)
        return 1
    done, gaps, problems = 0, 0, 0
    for robot_id, repos in plan:
        if not repos:
            print(f"gap {robot_id}: no repo listed for this robot in fleet.{profile}.yaml")
            gaps += 1
        for repo in repos:
            dest = root / "knowledge" / "cache" / robot_id / repo["name"]
            status, message = fetch_repo(repo["url"], repo["commit"], dest, refresh=args.refresh)
            label = f"{robot_id}/{repo['name']}"
            if status in ("ok", "cloned", "refreshed"):
                print(f"{status} {label} @ {repo['commit']} ({repo['role']}): {message}")
                done += 1
            else:
                print(f"{status.upper()} {label}: {message}")
                problems += 1
    print(f"FETCH: OK ({done} repos, {gaps} gaps)" if problems == 0 else f"FETCH: FAIL ({problems} problems)")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
