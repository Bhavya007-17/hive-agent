#!/usr/bin/env python3
"""Every robot's knowledge index is present and fresh against each fleet file's pins (bootstrap_ws.sh, Phase A9).

    scripts/index_check.py [--root DIR] [--profile laptop|desktop ...]

Freshness is hive_agent.knowledge.index.load_index's own rule: the indexed repos (names, commits, paths) equal
fleet.<profile>.yaml's repos for that robot. With no --profile every fleet.<profile>.yaml in the root is checked,
since one knowledge/index/<id>.json serves both machines. Read-only. Exit 0 all fresh, 1 otherwise.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hive_agent"))

from hive_agent.knowledge import index as kindex  # noqa: E402
from hive_agent.knowledge.errors import KnowledgeError  # noqa: E402


def check(root, profiles):
    """Lines and whether every robot of every profile has a fresh index."""
    lines, ok = [], True
    if not profiles:
        return [f"FAIL  no fleet.<profile>.yaml in {root}"], False
    for profile in profiles:
        try:
            robots = kindex.fleet_robot_ids(root, profile)
        except KnowledgeError as exc:
            lines.append(f"FAIL  fleet.{profile}.yaml: {exc}")
            ok = False
            continue
        for robot_id in robots:
            try:
                doc = kindex.load_index(root, robot_id, profile)
            except KnowledgeError as exc:
                lines.append(f"FAIL  index {robot_id} ({profile}): {exc}")
                ok = False
                continue
            repos = ", ".join(f"{r['name']}@{r['commit'][:12]}" for r in doc["repos"]) or "no repos"
            lines.append(f"ok    index {robot_id} ({profile}) fresh: {repos}")
    return lines, ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=str(HERE.parent))
    parser.add_argument("--profile", action="append", choices=kindex.PROFILES)
    args = parser.parse_args(argv)
    root = Path(args.root)
    profiles = args.profile or [p for p in kindex.PROFILES if (root / f"fleet.{p}.yaml").is_file()]
    lines, ok = check(root, profiles)
    print("\n".join(lines))
    print(f"INDEX: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
