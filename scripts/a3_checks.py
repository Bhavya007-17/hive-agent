#!/usr/bin/env python3
"""Judges and edits for the Phase A3 laptop self-check (scripts/a3_selfcheck.sh). No robot id is spelled here.

    a3_checks.py expected <index.json> <expected.yaml>      the facts table of the expected list: every entry must
                                                            be in the index with exactly its value (type included),
                                                            class, repo, commit, path, lines and method
    a3_checks.py set-value <file> <key> <old> <new>         replace the `value: <old>` that follows `<key>:` (the
                                                            only one; refused when absent or ambiguous)
    a3_checks.py bump-pin <root> <repo> <commit>            set the pinned commit of <repo> in <root>/fleet.*.yaml
                                                            (a pin bump, for the stale-index bad cases)
    a3_checks.py require <file> <text>...                   every text occurs in the file (the ask judge)

Exit status: 0 ok, 1 judged bad / refused, 2 usage error.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml


def _same(a, b):
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def mismatch(entry, fact, repo, commit):
    """None when the index fact is exactly the expected entry, else the first difference."""
    if fact is None:
        return "not extracted"
    src = fact["source"]
    for what, want, got in (("value", entry["value"], fact["value"]), ("class", entry["class"], fact["class"]),
                            ("repo", repo, src["repo"]), ("commit", commit, src["commit"]),
                            ("path", entry["path"], src["path"]),
                            ("lines", list(entry["lines"]), [src["line_start"], src["line_end"]]),
                            ("method", entry["method"], src["method"])):
        if not _same(want, got):
            return f"{what}: expected {want!r}, extracted {got!r}"
    return None


def cite(path, lines):
    return f"{path}:{lines[0]}" if lines[0] == lines[1] else f"{path}:{lines[0]}-{lines[1]}"


def judge_expected(index_doc, expected):
    """(table lines, number of mismatches)."""
    facts = {f["key"]: f for f in index_doc["facts"]}
    out, bad = [], 0
    for entry in expected["facts"]:
        problem = mismatch(entry, facts.get(entry["key"]), expected["repo"], expected["commit"])
        value = json.dumps(entry["value"], ensure_ascii=False)
        where = cite(entry["path"], entry["lines"])
        if problem:
            bad += 1
            out.append(f"MISMATCH  {entry['key']} = {value}  ({where}): {problem}")
        else:
            out.append(f"ok  {entry['key']} = {value}  {entry['class']}  {expected['repo']}:{where}  {entry['method']}")
    out.append(f"EXPECTED FACTS: {len(expected['facts']) - bad}/{len(expected['facts'])} exact"
               + ("" if not bad else f" ({bad} MISMATCH)"))
    return out, bad


def set_value(text, key, old, new):
    """The text with the value of `key` changed from old to new; ValueError unless exactly one such value exists."""
    pattern = re.compile(rf"(^[ \t]*{re.escape(key)}:[^\n]*\n(?:[ \t]*\n)*[ \t]*value:[ \t]*){re.escape(old)}(?=[ \t]*$)",
                         re.MULTILINE)
    found = pattern.findall(text)
    if len(found) != 1:
        raise ValueError(f"expected exactly one '{key}:' followed by 'value: {old}', found {len(found)}")
    return pattern.sub(lambda m: m.group(1) + new, text)


def bump_pin(root, repo, commit):
    """Set repo's commit in both fleet files of root; returns how many entries changed."""
    changed = 0
    for profile in ("laptop", "desktop"):
        path = Path(root) / f"fleet.{profile}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for robot in data["robots"]:
            for entry in robot.get("repos") or []:
                if entry["name"] == repo:
                    entry["commit"] = commit
                    changed += 1
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return changed


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a3_checks.py")
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("expected")
    e.add_argument("index")
    e.add_argument("expected")
    s = sub.add_parser("set-value")
    s.add_argument("file")
    s.add_argument("key")
    s.add_argument("old")
    s.add_argument("new")
    b = sub.add_parser("bump-pin")
    b.add_argument("root")
    b.add_argument("repo")
    b.add_argument("commit")
    r = sub.add_parser("require")
    r.add_argument("file")
    r.add_argument("text", nargs="+")
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    if args.command == "expected":
        lines, bad = judge_expected(json.loads(Path(args.index).read_text(encoding="utf-8")),
                                    yaml.safe_load(Path(args.expected).read_text(encoding="utf-8")))
        print("\n".join(lines))
        return 1 if bad else 0
    if args.command == "set-value":
        path = Path(args.file)
        try:
            path.write_text(set_value(path.read_text(encoding="utf-8"), args.key, args.old, args.new), encoding="utf-8")
        except ValueError as exc:
            print(f"a3_checks.py: refused: {exc}", file=sys.stderr)
            return 1
        print(f"set {args.key}: {args.old} -> {args.new} in {path}")
        return 0
    if args.command == "bump-pin":
        changed = bump_pin(args.root, args.repo, args.commit)
        print(f"pinned {args.repo} at {args.commit} in {changed} fleet entries under {args.root}")
        return 0 if changed else 1
    text = Path(args.file).read_text(encoding="utf-8")
    missing = [t for t in args.text if t not in text]
    for t in args.text:
        print(f"{'found  ' if t not in missing else 'MISSING'}  {t}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
